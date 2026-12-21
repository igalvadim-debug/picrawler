"""Small web control server for PiCrawler, running inside the voice service.

It shares the camera and the action queue with the voice assistant, so the
same process serves the live stream, accepts motions and the text input.

Endpoints (HTTP Basic auth or ?token=<password>):
  GET  /                 mobile control page
  GET  /stream           live MJPEG from the robot camera
  GET  /say              last dialog lines as JSON
  POST /say              {"text": "..."} -> robot answers as if it heard the text
  POST /say_audio?rate=  raw int16 mono PCM (phone microphone) -> GigaAM-v4
                         (Russian) -> same as /say; returns {"text": ...}
  POST /action           {"action": "forward*6"} -> queue a motion (last command wins)
  GET  /status           {"busy": bool, "queued": int, "frame_age": seconds, "network": {...}}
  GET  /network          current network mode + visible WiFi list on request (?scan=1)
  POST /network          {"mode":"ap"} | {"mode":"client","ssid":"..","password":".."}
                         -> switch between the Picrawler hotspot and the local LAN
  GET  /manifest.webmanifest, /icon-192.png, /icon-512.png   (home screen app)

Port, TLS certificate and password come from web/config.json (or
PICRAWLER_WEB_PASSWORD for the password).  HTTPS is needed for the phone
microphone (browsers only allow it on secure pages).
"""
import base64
import hmac
import io
import json
import os
import threading
import time

from flask import Flask, Response, jsonify, request, send_file
from werkzeug.serving import make_server

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
DEFAULT_CONFIG = {
    "user": "pi",
    "password": "",
    "host": "0.0.0.0",
    "port": 8443,
    "http_port": 8080,
    "ssl_cert": "certs/cert.pem",
    "ssl_key": "certs/key.pem",
    "fps": 12,
    "quality": 70,
    "camera_sleep_s": 30,      # camera sleeps after this many seconds without a viewer (0 = never)
}

# PiCamera2 pixel formats: which channel order capture_array() returns
BGR_FORMATS = ("BGR888", "XBGR8888", "BGRA8888")


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    env_pw = os.environ.get("PICRAWLER_WEB_PASSWORD")
    if env_pw:
        cfg["password"] = env_pw
    return cfg


class CameraFeed:
    """Single owner of the camera: produces JPEG frames for the stream and the LLM."""

    def __init__(self, picam2, fps=12, quality=70, idle_sleep_s=0):
        self.picam2 = picam2
        self.period = 1.0 / max(1, int(fps))
        self.quality = int(quality)
        self.idle_s = float(idle_sleep_s or 0)
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._ts = 0.0
        self._running = False
        self._thread = None
        self._error_logged = False
        self._clients = 0                  # open /stream connections
        self._last_client = time.time()
        self._sleeping = False             # camera stopped to save power
        self._wake = threading.Event()

    @property
    def running(self):
        return self._running

    @property
    def sleeping(self):
        return self._sleeping

    def client_enter(self):
        with self._cond:
            self._clients += 1
            self._last_client = time.time()
        self._wake.set()

    def client_leave(self):
        with self._cond:
            self._clients = max(0, self._clients - 1)
            self._last_client = time.time()

    def wake(self):
        """Wake a sleeping camera (viewer connects or the LLM needs a snapshot)."""
        self._wake.set()
        t0 = time.time()
        while self._sleeping and time.time() - t0 < 2.5:
            time.sleep(0.05)

    def start(self):
        if self._running:
            return
        self._running = True
        self._last_client = time.time()
        self._thread = threading.Thread(target=self._loop, name="camera-feed", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._wake.set()

    def _grab_jpeg(self):
        from PIL import Image

        arr = self.picam2.capture_array("main")
        try:
            fmt = self.picam2.stream_configuration("main").get("format", "")
        except Exception:
            fmt = ""
        if arr.ndim == 3 and arr.shape[2] >= 3:
            if fmt in BGR_FORMATS:
                arr = arr[:, :, 2::-1]          # BGR(A) -> RGB
            else:
                arr = arr[:, :, :3]
        img = Image.fromarray(arr)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.quality)
        return buf.getvalue()

    def _loop(self):
        while self._running:
            t0 = time.time()
            if self._sleeping:
                # camera is stopped: wait for a viewer or a snapshot request
                self._wake.wait(0.5)
                if not self._running:
                    break
                if self._wake.is_set():
                    self._wake.clear()
                    try:
                        self.picam2.start()
                        time.sleep(0.3)
                        self._sleeping = False
                        print("[cam] wake", flush=True)
                    except Exception as exc:
                        print("[cam] wake failed: %s" % exc, flush=True)
                        time.sleep(1.0)
                continue
            try:
                jpg = self._grab_jpeg()
                with self._cond:
                    self._jpeg = jpg
                    self._seq += 1
                    self._ts = time.time()
                    self._cond.notify_all()
                self._error_logged = False
            except Exception as exc:
                if not self._error_logged:
                    print("[web] camera frame failed: %s" % exc, flush=True)
                    self._error_logged = True
                time.sleep(0.5)
            if self.idle_s > 0:
                with self._cond:
                    idle = self._clients == 0 and (time.time() - self._last_client) >= self.idle_s
                if idle:
                    try:
                        self.picam2.stop()
                        self._sleeping = True
                        self._wake.clear()
                        with self._cond:
                            self._ts = 0.0
                        print("[cam] sleep (no viewers)", flush=True)
                        continue
                    except Exception as exc:
                        print("[cam] sleep failed: %s" % exc, flush=True)
            delay = self.period - (time.time() - t0)
            if delay > 0:
                time.sleep(delay)

    def latest(self):
        with self._cond:
            return self._seq, self._jpeg, self._ts

    def wait_newer(self, last_seq, timeout=2.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._jpeg, self._ts

    def save_jpeg(self, path, max_age=1.5, wait=2.0):
        """Save the newest frame to `path` (for the LLM). Waits for a fresh one."""
        if self._sleeping:
            self.wake()
        deadline = time.time() + wait
        while True:
            seq, jpg, ts = self.latest()
            if jpg is not None and time.time() - ts <= max_age:
                with open(path, "wb") as f:
                    f.write(jpg)
                return
            if time.time() > deadline:
                if jpg is None:
                    raise RuntimeError("no camera frame available")
                with open(path, "wb") as f:
                    f.write(jpg)
                return
            time.sleep(0.05)


class WebControl:
    """Flask app served from a background thread."""

    def __init__(self, crawler, config=None):
        self.crawler = crawler
        self.cfg = config or load_config()
        self.host = self.cfg["host"]
        self.port = int(self.cfg["port"])
        self.user = self.cfg["user"]
        self.password = self.cfg["password"] or ""
        self._server = None
        self._thread = None
        self._redirect = None
        self.ssl_context = None
        cert, key = self.cfg.get("ssl_cert"), self.cfg.get("ssl_key")
        if cert and key:
            cert = cert if os.path.isabs(cert) else os.path.join(HERE, cert)
            key = key if os.path.isabs(key) else os.path.join(HERE, key)
            if os.path.isfile(cert) and os.path.isfile(key):
                self.ssl_context = (cert, key)
        self.app = Flask(__name__, static_folder=None)
        self.app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024     # 30 s phone audio
        self._net_cache = None
        self._add_routes()

    # ── auth ─────────────────────────────────────────────────────────

    def _check_auth(self):
        if not self.password:
            return True
        header = request.headers.get("Authorization", "")
        if header.startswith("Basic "):
            try:
                raw = base64.b64decode(header[6:]).decode("utf-8")
                user, _, pw = raw.partition(":")
            except Exception:
                return False
            return hmac.compare_digest(user, self.user) and hmac.compare_digest(pw, self.password)
        token = request.args.get("token") or request.headers.get("X-Token") or ""
        return bool(token) and hmac.compare_digest(token, self.password)

    def _guard(self):
        if not self._check_auth():
            return Response(
                "Login required",
                401,
                {"WWW-Authenticate": 'Basic realm="PiCrawler", charset="UTF-8"'},
            )
        return None

    # ── network status (cached: nmcli calls are too slow for every poll) ──

    NET_STATUS_TTL = 5.0

    def _net_status(self):
        nm = getattr(self.crawler, "net", None)
        if nm is None:
            return None
        now = time.time()
        cache = getattr(self, "_net_cache", None)
        if cache is None or now - cache[0] >= self.NET_STATUS_TTL:
            try:
                cache = (now, nm.status())
            except Exception as exc:
                cache = (now, {"mode": None, "error": str(exc)})
            self._net_cache = cache
        return cache[1]

    # ── routes ───────────────────────────────────────────────────────

    def _add_routes(self):
        app = self.app
        app.before_request(self._guard)

        def index():
            return send_file(os.path.join(HERE, "index.html"), mimetype="text/html", max_age=0)

        def manifest():
            return jsonify({
                "name": "Пик — PiCrawler",
                "short_name": "Пик",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0e1116",
                "theme_color": "#0e1116",
                "icons": [
                    {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
                    {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"},
                ],
            })

        def icon(name):
            path = os.path.join(HERE, name)
            if not os.path.isfile(path):
                return Response("no icon", 404)
            return send_file(path, mimetype="image/png", max_age=86400)

        def stream():
            feed = getattr(self.crawler, "feed", None)
            if feed is None:
                return Response("camera is off", 503, mimetype="text/plain")

            def gen():
                last = -1
                feed.client_enter()
                try:
                    while True:
                        seq, jpg, _ts = feed.wait_newer(last, timeout=2.0)
                        if jpg is None or seq == last:
                            if not feed.running:
                                break
                            continue
                        last = seq
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                            + jpg + b"\r\n"
                        )
                except (GeneratorExit, BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    feed.client_leave()

            return Response(
                gen(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
            )

        def action():
            data = request.get_json(silent=True) or {}
            act = str(data.get("action") or "").strip().lower()
            if not act:
                return jsonify({"ok": False, "error": "empty action"}), 400
            music = str(data.get("music") or "").strip()
            try:
                if music:
                    count = self.crawler.web_action(act, music)
                else:
                    count = self.crawler.web_action(act)
            except ValueError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            return jsonify({"ok": True, "queued": count})

        def media():
            folder = os.path.join(os.path.dirname(HERE), "musics")
            items = []
            try:
                for fn in sorted(os.listdir(folder)):
                    p = os.path.join(folder, fn)
                    if (fn.lower().endswith((".mp3", ".wav", ".ogg")) and not fn.startswith(".")
                            and os.path.isfile(p) and os.path.getsize(p) > 2000):
                        items.append(fn)
            except OSError:
                pass
            return jsonify({"music": items})

        def say():
            if request.method == "GET":
                return jsonify({
                    "log": self.crawler.dialog_log(40),
                    "busy": bool(getattr(self.crawler, "_busy", False)),
                })
            data = request.get_json(silent=True) or {}
            text = str(data.get("text") or "").strip()
            if not text:
                return jsonify({"ok": False, "error": "empty text"}), 400
            self.crawler.say_text(text[:500])
            return jsonify({"ok": True})

        def say_audio():
            data = request.get_data(cache=False)
            rate = request.args.get("rate", type=int) or 0
            ctype = (request.headers.get("Content-Type") or "").lower()
            if len(data) < 800:
                return jsonify({"ok": False, "error": "too short"}), 400
            raw_pcm = "octet-stream" in ctype and rate > 0
            if raw_pcm:
                # raw 16-bit mono PCM from the browser (legacy path)
                if len(data) > 2 * rate * 30:                    # > 30 s
                    return jsonify({"ok": False, "error": "too long"}), 400
                if len(data) % 2:
                    data = data[:-1]
                try:
                    text = self.crawler.say_audio(data, rate)
                except Exception as exc:
                    print("[web] say_audio failed: %s" % exc, flush=True)
                    return jsonify({"ok": False, "error": str(exc)}), 500
            else:
                # encoded audio from MediaRecorder (webm/opus, mp4, ogg): ffmpeg on the Pi
                if len(data) > 6 * 1024 * 1024:
                    return jsonify({"ok": False, "error": "too big"}), 413
                try:
                    text = self.crawler.say_audio_encoded(data, ctype)
                except Exception as exc:
                    print("[web] say_audio failed: %s" % exc, flush=True)
                    return jsonify({"ok": False, "error": str(exc)}), 500
            return jsonify({"ok": True, "text": text})

        def status():
            feed = getattr(self.crawler, "feed", None)
            seq, jpg, ts = feed.latest() if feed is not None else (0, None, 0.0)
            data = {
                "busy": bool(getattr(self.crawler, "_busy", False)),
                "queued": self.crawler.action_queue.qsize(),
                "frame_seq": seq,
                "frame_age": round(time.time() - ts, 2) if ts else None,
            }
            if hasattr(self.crawler, "status"):
                data.update(self.crawler.status())
            net = self._net_status()
            if net:
                data["network"] = net
            return jsonify(data)

        def _net():
            nm = getattr(self.crawler, "net", None)
            if nm is None:
                return jsonify({"ok": False, "error": "network control not available"}), 503
            return nm

        def network_get():
            nm = _net()
            out = nm.status()
            out["ok"] = True
            if request.args.get("scan") in ("1", "true", "yes"):
                out["networks"] = nm.scan()
            return jsonify(out)

        def network_post():
            nm = _net()
            data = request.get_json(silent=True) or {}
            mode = str(data.get("mode") or "").strip().lower()
            ssid = str(data.get("ssid") or "").strip()
            password = str(data.get("password") or "")
            try:
                st = nm.apply_mode(mode, ssid=ssid, password=password)
            except (ValueError, RuntimeError) as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            # tell the page where to find us next (the address changes with the mode)
            return jsonify({"ok": True, "switching": True, "new_url": st.get("url"),
                            "mode": st.get("mode"), "ip": st.get("ip")})

        app.add_url_rule("/", "index", index)
        app.add_url_rule("/manifest.webmanifest", "manifest", manifest)
        app.add_url_rule("/icon-192.png", "icon192", lambda: icon("icon-192.png"))
        app.add_url_rule("/icon-512.png", "icon512", lambda: icon("icon-512.png"))
        app.add_url_rule("/stream", "stream", stream)
        app.add_url_rule("/action", "action", action, methods=["POST"])
        app.add_url_rule("/say", "say", say, methods=["GET", "POST"])
        app.add_url_rule("/say_audio", "say_audio", say_audio, methods=["POST"])
        def move():
            data = request.get_json(silent=True) or {}
            try:
                self.crawler.web_move(str(data.get("dir") or ""))
            except ValueError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            return jsonify({"ok": True, "dir": str(data.get("dir") or "").lower()})

        def music():
            data = request.get_json(silent=True) or {}
            try:
                state = self.crawler.music_command(data)
            except ValueError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            out = {"ok": True}
            out.update(state)
            return jsonify(out)

        def power():
            data = request.get_json(silent=True) or {}
            act = str(data.get("action") or "shutdown").strip().lower()
            if act != "shutdown":
                return jsonify({"ok": False, "error": "unknown power action"}), 400
            fn = getattr(self.crawler, "power_off", None)
            if fn is None:
                return jsonify({"ok": False, "error": "not supported"}), 500
            fn()
            return jsonify({"ok": True, "shutdown": True})

        app.add_url_rule("/status", "status", status)
        app.add_url_rule("/media", "media", media)
        app.add_url_rule("/move", "move", move, methods=["POST"])
        app.add_url_rule("/music", "music", music, methods=["POST"])
        app.add_url_rule("/power", "power", power, methods=["POST"])
        app.add_url_rule("/network", "network_get", network_get, methods=["GET"])
        app.add_url_rule("/network", "network_post", network_post, methods=["POST"])

    # ── lifecycle ────────────────────────────────────────────────────

    def start(self):
        if self._server is not None:
            return
        self._server = make_server(self.host, self.port, self.app, threaded=True,
                                   ssl_context=self.ssl_context)
        self._thread = threading.Thread(target=self._server.serve_forever, name="web-control", daemon=True)
        self._thread.start()
        print("[web] serving on %s://%s:%d (auth: %s)" % (
            "https" if self.ssl_context else "http", self.host, self.port,
            "on" if self.password else "OFF"), flush=True)
        # plain HTTP port: only sends the browser to the https page (typing the
        # bare IP without https:// in the phone is the usual mistake)
        http_port = int(self.cfg.get("http_port") or 0)
        if self.ssl_context and http_port and http_port != self.port:
            try:
                redirect_app = Flask("redirect-to-https")
                target_port = self.port

                @redirect_app.route("/", defaults={"path": ""})
                @redirect_app.route("/<path:path>")
                def _to_https(path=""):
                    host = request.host.split(":")[0]
                    url = "https://%s:%d/%s" % (host, target_port, path)
                    if request.query_string:
                        url += "?" + request.query_string.decode("utf-8", "replace")
                    return Response("", 302, {"Location": url})

                self._redirect = make_server(self.host, http_port, redirect_app, threaded=True)
                threading.Thread(target=self._redirect.serve_forever, name="web-redirect",
                                 daemon=True).start()
                print("[web] http://%s:%d redirects to https" % (self.host, http_port), flush=True)
            except Exception as exc:
                print("[web] http redirect port failed: %s" % exc, flush=True)

    def stop(self):
        server, self._server = self._server, None
        for srv in (server, self._redirect):
            if srv is not None:
                try:
                    srv.shutdown()
                except Exception:
                    pass
        self._redirect = None
