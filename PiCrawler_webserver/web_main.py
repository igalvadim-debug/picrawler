"""PiCrawler web control + phone voice service (systemd unit: picrawler-web).

This process owns the camera and the servos, so picrawler-voice.service must
be stopped while it runs (the unit does that itself, `Conflicts=`).

Voice from the phone microphone:
  browser records 16-bit PCM -> POST /say_audio?rate=... -> GigaAM-v4 (Russian,
  ONNX INT8 in /home/pi/gigaam) -> text -> LLM chain -> Piper TTS -> action queue.

Text typed on the page goes the same way.  Actions from the page and from the
LLM share one queue; a newer command cancels the running one (last wins).
"""
import math
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.dirname(HERE)
for _p in (EXAMPLES, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from picrawler import Picrawler
from llm_chain import ChainLLM
# API keys: put them into examples/secret.py or into the environment (never commit them)
try:
    from secret import LOCAL_API_KEY, VERCEL_API_KEY, DEEPSEEK_API_KEY
except ImportError:
    LOCAL_API_KEY = os.environ.get("LOCAL_API_KEY", "")
    VERCEL_API_KEY = os.environ.get("VERCEL_API_KEY", "")
    DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
from server import CameraFeed, WebControl, load_config
from net_manager import NetManager, DEFAULT_AP_SSID, DEFAULT_AP_PASSWORD

GIGAAM_DIR = "/home/pi/gigaam"
TARGET_SR = 16000
MIN_RMS = 0.004          # quieter than this = nobody spoke
IMG_PATH = os.path.join(HERE, "img_input.jpeg")

# motions whose gait parity must be toggled (copied from Picrawler.do_action)
GAIT = ["forward", "backward", "turn left", "turn right", "turn left angle", "turn right angle"]

DANCE_MAX_STEPS = 140     # full library dance is ~870 steps (minutes); keep it short
MAX_REPEAT = 20           # "forward*N" upper bound
MAX_ACTIONS = 80          # per answer

# battery: 2S 18650 pack, linear guess between these voltages
BATTERY_EMPTY_V = 6.4
BATTERY_FULL_V = 8.4
BATTERY_CACHE_S = 5.0

# ready-made room patrol (~40 s): walk, turn, look around
PATROL = (
    ["forward"] * 6 + ["turn right"] * 3 + ["look left", "look right"] +
    ["forward"] * 6 + ["turn left"] * 3 + ["look up", "look down"] +
    ["forward"] * 6 + ["turn left"] * 3 + ["look left", "look right"] +
    ["forward"] * 6 + ["turn right"] * 3
)

# leg order in a step: [right front, left front, left rear, right rear]
# extra one-frame poses that are not in Picrawler.MoveList (mm: x, y, z)
POSE_FRAMES = {
    # stand on the front legs, fold both rear legs under the body
    "tuck rear": [
        [[45, 45, -50], [45, 45, -50], [34, 30, -42], [34, 30, -42]],
        [[45, 45, -50], [45, 45, -50], [22, 16, -33], [22, 16, -33]],
    ],
}

# poses that stay until the next command (no automatic sit afterwards)
HOLD_ACTIONS = ("stand", "sit", "stop", "look up", "look down", "tuck rear")

# leg numbers as on the PiCrawler controller (1 right front, 2 left front,
# 3 left rear, 4 right rear) -> step order [right front, left front, left rear, right rear]
DANCE_SPEED = 100
DANCE_SECONDS = 12.0
DANCE_DOWN = [[45, 45, -50], [45, 45, -50], [45, 45, -50], [45, 45, -50]]
DANCE_LIFT = {
    "right": [[45, 45, -30], [45, 45, -50], [45, 45, -50], [45, 45, -30]],   # legs 1 + 4
    "left":  [[45, 45, -50], [45, 45, -30], [45, 45, -30], [45, 45, -50]],   # legs 2 + 3
}
# twice right, twice left, then once each -> repeat until DANCE_SECONDS
DANCE_PATTERN = ("right", "right", "left", "left", "right", "left")
MUSIC_EXTS = (".mp3", ".wav", ".ogg")
MUSIC_DIR = os.path.join(EXAMPLES, "musics")

# continuous driving: the D-pad starts a direction, it walks until stop.
# diagonals alternate walk + turn. Keys match the page buttons.
DRIVE_PATTERNS = {
    "forward":        ("forward",),
    "backward":       ("backward",),
    "left":           ("turn left",),
    "right":          ("turn right",),
    "forward-left":   ("forward", "turn left"),
    "forward-right":  ("forward", "turn right"),
    "backward-left":  ("backward", "turn left"),
    "backward-right": ("backward", "turn right"),
}

# spoken / typed stop words: stop at once, without asking the LLM
STOP_WORDS = {"стоп", "stop", "стой", "хватит", "замри", "остановись", "тормозни"}

# face recognition for the nephew Kirill: photos in examples/faces/kirill/*.jpg
FACE_DIR = os.path.join(EXAMPLES, "faces")
KIRILL_GREETINGS = (
    "Привет, Кирил! Как же рад тебя видеть!",
    "Кирил, привет! Отлично, что ты зашёл!",
    "Здравствуй, Кирил! Рад встрече!",
    "Привет-привет, Кирил! Давно не виделись!",
    "Кирилл, добрый день! Рад тебя приветствовать!",
    "Приветствую, Кирил! Как дела?",
    "О, Кирил! Привет! Рад тебя видеть!",
    "Привет, дружище Кирил! Как жизнь?",
    "Добрый вечер, Кирил! Прошу, располагайся!",
    "Привет, Кирил! С возвращением!",
    "Кирил, здравствуй! Рад новой встрече!",
    "Привет! Рад тебя видеть, Кирил! Как сам?",
)
# messages that make the robot look at the camera and greet Kirill when it sees him
GREET_RE = re.compile(
    r"(привет|приветств|здравств|здоров|хай|салют|добр(ое|ый|ого)\s+(утро|день|вечер)|кирил|"
    r"поздорова|поприветств|рад\s+тебя\s+видеть|кто\s+(это|там|приш[её]л))", re.I)

NAME = "Пик"
TTS_MODEL = "ru_RU-dmitri-medium"

# Same instructions as 18_voice_active_crawler_ru.py (kept in sync by hand)
INSTRUCTIONS = """
Ты — робот-паук Пикраулер на Raspberry Pi от SunFounder. У тебя есть ИИ, похожий на JARVIS из Железного человека. Ты можешь разговаривать с людьми и выполнять действия по смыслу разговора.

## Твоё железо
- 12 сервоприводов управляют 4 ногами (3 сервопривода на ногу)
- Камера для зрения
- Аккумулятор 7,4 В 18650
- Корпус из алюминиевого сплава

## Действия, которые ты умеешь выполнять:
["forward", "backward", "turn left", "turn right", "sit", "stand", "wave", "push up", "dance", "look left", "look right", "look up", "look down", "tuck rear", "patrol"]

- look up / look down — поднять или опустить камеру (взгляд вверх/вниз), поза держится до следующей команды.
- tuck rear — поджать задние лапы: робот садится на задние лапы, передние остаются стоять, поза держится до следующей команды.

- Каждое действие — это ОДИН короткий шаг или поворот (forward ≈ 3,3 см). Чтобы движение было заметным, добавляй повтор через *N, например: forward*6, turn left*3 (максимум *20). Для «полметра вперёд» — forward*15, для «метр» — forward*30 (≈3,3 см на шаг), для «10 см» — forward*3.
- patrol — готовый обход комнаты примерно на 40 секунд. Используй его, когда просят патрулировать, охранять или обойти комнату.
- dance — короткий танец примерно на 25 секунд.

## Требования к ответу
### Формат
Сначала обычный текст ответа по-русски. Потом с новой строки — строка действий: слово ACTIONS: и названия действий через запятую.
Пример:
Сейчас пройду немного вперёд.
ACTIONS: forward*6

Не пиши в ответе служебные слова-подсказки (например, «ТЕКСТ_ОТВЕТА») — только сам ответ и строку ACTIONS.

### Язык
- Текст ответа пиши ПО-РУССКИ.
- Слово ACTIONS и названия действий пиши ТОЛЬКО ПО-АНГЛИЙСКИ, точно как в списке выше (например: ACTIONS: forward, wave).
- Если действие не нужно, напиши: ACTIONS: stop

### Стиль
Тон: живой, позитивный, с юмором
Люби шутки, метафоры и добрые подколки
Длина ответа: умеренно подробно

## Другие требования
- Понимай шутки и подыгрывай им
- Для математических задач сразу давай итоговый результат
- Ты знаешь, что ты робот-паук
"""


class WebRobot:
    """Servos + camera + GigaAM STT + LLM + TTS for the web service."""

    # name: (motion_name, speed, max_steps)
    ACTION_MAP = {
        "forward":      ("forward", 80, None),
        "backward":     ("backward", 80, None),
        "turn left":    ("turn left", 80, None),
        "turn right":   ("turn right", 80, None),
        "sit":          ("sit", 50, None),
        "stand":        ("stand", 50, None),
        "wave":         ("wave", 60, None),
        "push up":      ("push_up", 50, None),
        "dance":        ("dance", 80, DANCE_MAX_STEPS),
        "look left":    ("look_left", 60, None),
        "look right":   ("look_right", 60, None),
        "look up":      ("look_up", 60, None),
        "look down":    ("look_down", 60, None),
        "tuck rear":    ("tuck rear", 50, None),
    }

    def __init__(self, cfg):
        self.cfg = cfg
        self.crawler = Picrawler()
        time.sleep(1)
        self.cam = None
        self.feed = None
        self.web = None
        self.action_queue = queue.Queue()
        self._abort = threading.Event()       # set -> current motion is dropped
        self._busy = False                    # action thread runs a motion
        self._servo_lock = threading.RLock()
        self._cmd_seq = 0
        self._dialog = deque(maxlen=60)
        self._dialog_lock = threading.Lock()
        self._texts = queue.Queue()           # texts to think about (newest wins)
        self._thinking = False
        self._speaking = False
        self._running = False
        self._battery = None
        self._battery_ts = 0.0
        self._audio_proc = None
        self._music_name = None
        self._music_volume = 75
        self._dance_music = None
        self._drive_dir = None                # direction while walking, else None
        self._powering_off = False
        self._face = None                     # FaceID, loaded on first use
        self._llm = None
        self._tts = None
        self._stt = None
        self._stt_lock = threading.Lock()
        self._model_lock = threading.Lock()
        # WiFi mode: Picrawler hotspot <-> local network (page dropdown, /network API)
        self.net = NetManager(
            ap_ssid=cfg.get("ap_ssid", DEFAULT_AP_SSID),
            ap_password=cfg.get("ap_password", DEFAULT_AP_PASSWORD),
        )

    # ── startup / shutdown ───────────────────────────────────────────

    def start(self):
        self._running = True
        self._init_camera()
        threading.Thread(target=self._action_handler, name="actions", daemon=True).start()
        threading.Thread(target=self._dictation_worker, name="dictation", daemon=True).start()
        self._sit()
        self.web = WebControl(self, self.cfg)
        self.web.start()
        threading.Thread(target=self._warmup, name="warmup", daemon=True).start()
        # restore the WiFi mode chosen on the page (client networks do not
        # auto-reconnect after a manual switch; AP profile is applied here too)
        threading.Thread(target=self.net.restore_on_boot, name="net-restore", daemon=True).start()

    def _init_camera(self):
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(main={"size": (640, 480)}))
        try:
            cam.options["quality"] = 70
        except Exception:
            pass
        cam.start()
        time.sleep(0.3)
        self.cam = cam
        self.feed = CameraFeed(cam, fps=self.cfg.get("fps", 12), quality=self.cfg.get("quality", 70),
                               idle_sleep_s=self.cfg.get("camera_sleep_s", 30))
        self.feed.start()

    def _warmup(self):
        """Load GigaAM and Piper in the background, so the first request is fast."""
        for name, fn in (("GigaAM-v4", self._get_stt), ("Piper TTS", self._get_tts)):
            try:
                fn()
                print("[web] %s ready" % name, flush=True)
            except Exception as exc:
                print("[web] %s warmup failed: %s" % (name, exc), flush=True)

    def stop(self):
        self._running = False
        self._abort.set()
        if self.web is not None:
            self.web.stop()
        if self.feed is not None:
            self.feed.stop()
        try:
            self._sit()
        except Exception:
            pass
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass

    # ── dialog log / status ──────────────────────────────────────────

    def _log(self, role, text):
        if not text:
            return
        with self._dialog_lock:
            self._dialog.append({"ts": time.time(), "role": role, "text": str(text)})
        print("[log] %s: %s" % (role, text), flush=True)

    def dialog_log(self, n=40):
        with self._dialog_lock:
            return list(self._dialog)[-n:]

    def battery(self):
        """Battery voltage and percent (2S 18650), cached for a few seconds."""
        now = time.time()
        if self._battery is not None and now - self._battery_ts < BATTERY_CACHE_S:
            return self._battery
        try:
            from robot_hat.device import get_battery_voltage
            v = float(get_battery_voltage())
            pct = int(round((v - BATTERY_EMPTY_V) / (BATTERY_FULL_V - BATTERY_EMPTY_V) * 100))
            self._battery = {"voltage": round(v, 2), "percent": max(0, min(100, pct))}
            self._battery_ts = now
        except Exception as exc:
            print("[web] battery read failed: %s" % exc, flush=True)
        return self._battery

    def status(self):
        b = self.battery() or {}
        return {
            "thinking": self._thinking,
            "speaking": self._speaking,
            "battery_percent": b.get("percent"),
            "battery_voltage": b.get("voltage"),
            "drive": self._drive_dir,
            "music": self.music_state(),
            "camera": "sleep" if (self.feed is not None and self.feed.sleeping) else "on",
        }

    # ── WiFi mode (access point <-> local network) ───────────────────

    def net_status(self):
        try:
            return self.net.status()
        except Exception as exc:
            return {"mode": None, "error": str(exc)}

    def net_apply(self, mode, ssid=None, password=None):
        """Switch the WiFi; returns status dict. Raises ValueError/RuntimeError."""
        st = self.net.apply_mode(mode, ssid=ssid, password=password)
        self._log("app", "сеть: %s" % ("точка доступа " + self.net.ap_ssid
                                       if st.get("mode") == "ap" else "локальная сеть"))
        print("[net] switched to %s (%s)" % (st.get("mode"), st.get("url")), flush=True)
        return st

    # ── power off (page button) ──────────────────────────────────────

    def power_off(self):
        """Shut the Pi down safely: stop music, sit down, then poweroff."""
        if self._powering_off:
            return False
        self._powering_off = True
        print("[web] power off requested", flush=True)
        threading.Thread(target=self._power_off_worker, name="poweroff", daemon=True).start()
        return True

    def _power_off_worker(self):
        time.sleep(1.0)                   # let the HTTP answer leave first
        try:
            self._stop_music()
            self.command_actions(["stop"])
            self._wait_idle(4.0)
            self._log("app", "выключение")
        except Exception as exc:
            print("[web] power off prep: %s" % exc, flush=True)
        print("[web] shutting down now", flush=True)
        try:
            subprocess.Popen(["systemctl", "poweroff"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            print("[web] poweroff failed: %s" % exc, flush=True)
            self._powering_off = False

    # ── speech recognition (GigaAM-v4, Russian) ──────────────────────

    def _get_stt(self):
        with self._model_lock:
            if self._stt is None:
                if GIGAAM_DIR not in sys.path:
                    sys.path.insert(0, GIGAAM_DIR)
                import transcribe as gigaam_module
                t0 = time.time()
                self._stt = gigaam_module.GigaAMOnnx(GIGAAM_DIR)
                print("[stt] GigaAM-v4 loaded in %.1fs" % (time.time() - t0), flush=True)
            return self._stt

    def transcribe(self, pcm_int16, samplerate):
        """int16 mono PCM @ samplerate -> Russian text (GigaAM-v4)."""
        from scipy.signal import resample_poly

        samplerate = int(samplerate or TARGET_SR)
        if samplerate < 4000 or samplerate > 192000:
            raise ValueError("bad sample rate: %d" % samplerate)
        sig = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
        if sig.size < samplerate // 4:          # < 0.25 s
            return ""
        rms = float(np.sqrt(np.mean(sig ** 2)))
        if rms < MIN_RMS:
            print("[stt] too quiet: rms=%.4f" % rms, flush=True)
            return ""
        if samplerate != TARGET_SR:
            g = math.gcd(samplerate, TARGET_SR)
            sig = resample_poly(sig, TARGET_SR // g, samplerate // g).astype(np.float32)
        pk = float(np.abs(sig).max())
        if pk > 0:
            sig = np.clip(sig / pk * 0.9, -1.0, 1.0).astype(np.float32)
        sig = np.ascontiguousarray(sig, dtype=np.float32)
        with self._stt_lock:
            stt = self._get_stt()
            t0 = time.time()
            result = stt.transcribe_array(sig)
            text = (result.e2e or result.raw or "").strip()
        print("[stt] %.2fs audio -> %.2fs -> %r" % (len(sig) / float(TARGET_SR), time.time() - t0, text),
              flush=True)
        return text

    def say_audio(self, pcm_int16, samplerate):
        """Phone microphone audio -> GigaAM text -> queue like typed text."""
        text = self.transcribe(pcm_int16, samplerate)
        if text:
            self.say_text(text)
        return text

    def say_audio_encoded(self, data, ctype="audio/webm"):
        """Encoded audio from the phone (MediaRecorder: webm/opus, mp4, ogg) -> GigaAM."""
        ctype = (ctype or "").lower()
        if "mp4" in ctype or "m4a" in ctype or "aac" in ctype:
            suffix = ".mp4"
        elif "ogg" in ctype:
            suffix = ".ogg"
        elif "mpeg" in ctype or "mp3" in ctype:
            suffix = ".mp3"
        else:
            suffix = ".webm"
        fd, path = tempfile.mkstemp(prefix="say_", suffix=suffix, dir="/tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(TARGET_SR), "-"],
                capture_output=True, timeout=30)
            if proc.returncode != 0:
                raise RuntimeError("ffmpeg: %s" % proc.stderr.decode("utf-8", "replace").strip()[:200])
            pcm = proc.stdout
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        print("[stt] decoded %s: %d bytes -> %.2fs @16k" % (
            suffix, len(data), len(pcm) / 2.0 / TARGET_SR), flush=True)
        pcm = pcm[: len(pcm) // 2 * 2]
        if len(pcm) < 2 * TARGET_SR // 4:          # < 0.25 s
            return ""
        text = self.transcribe(pcm, TARGET_SR)
        if text:
            self.say_text(text)
        return text

    # ── face recognition: Kirill greeting ────────────────────────────

    def _get_face_id(self):
        with self._model_lock:
            if self._face is None:
                from face_id import FaceID
                self._face = FaceID(FACE_DIR)
            return self._face

    def identify_kirill(self):
        """Look at the camera picture: ('kirill', source) if Kirill is in front, else None.

        First by the photos in examples/faces/kirill; if there are no photos yet (or
        no photo match), a child (up to ~12 years) counts as Kirill: he is the only
        child that comes to visit.
        """
        try:
            face = self._get_face_id()
            if self.feed is None:
                return None
            self.feed.save_jpeg(IMG_PATH)
            img = face.load(IMG_PATH)
            if img is None:
                return None
            if face.enabled:
                found = face.identify(img)
                if found:
                    print("[face] %s recognized by photo (dist %.1f)" % found, flush=True)
                    return ("kirill", "photo dist %.1f" % found[1])
            guess = face.age_guess(img)
            if guess and guess.get("is_child"):
                return ("kirill", "child %s p=%.2f" % (guess["label"], guess["child_prob"]))
        except Exception as exc:
            print("[face] check failed: %s" % exc, flush=True)
        return None

    def _greet_kirill(self, text):
        """A greeting (or 'Kirill') while Kirill is on the camera -> random phrase, no LLM."""
        if not GREET_RE.search(text):
            return False
        found = self.identify_kirill()
        if not found:
            return False
        greeting = random.choice(KIRILL_GREETINGS)
        self._log("you", text)
        self._log("robot", greeting)
        print("[face] Kirill recognized (%s), greeting: %s" % (found[1], greeting), flush=True)
        self._speaking = True
        try:
            self._get_tts().say(greeting)
        except Exception as exc:
            print("[tts] failed: %s" % exc, flush=True)
        finally:
            self._speaking = False
        return True

    # ── text input (typed on the page or from GigaAM) ────────────────

    def say_text(self, text):
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")
        try:
            while True:
                self._texts.get_nowait()       # newest text wins
        except queue.Empty:
            pass
        self._texts.put(text[:500])

    def _get_tts(self):
        with self._model_lock:
            if self._tts is None:
                from picrawler.tts import Piper
                t0 = time.time()
                self._tts = Piper(model=TTS_MODEL)
                print("[tts] Piper %s loaded in %.1fs" % (TTS_MODEL, time.time() - t0), flush=True)
            return self._tts

    def _get_llm(self):
        with self._model_lock:
            if self._llm is None:
                llm = ChainLLM(local_api_key=LOCAL_API_KEY, vercel_api_key=VERCEL_API_KEY,
                               deepseek_api_key=DEEPSEEK_API_KEY)
                llm.set_instructions(INSTRUCTIONS)
                self._llm = llm
            return self._llm

    def _dictation_worker(self):
        while self._running:
            try:
                text = self._texts.get(timeout=0.5)
            except queue.Empty:
                continue
            word = re.sub(r"[\W_]+", "", text.lower())
            if word in STOP_WORDS:
                self._log("you", text)
                self.command_actions(["stop"])
                print("[web] stop word: %r" % text, flush=True)
                continue
            if self._greet_kirill(text):
                continue
            self._thinking = True
            t0 = time.time()
            try:
                self._log("you", text)
                llm = self._get_llm()
                image_path = None
                if self.feed is not None:
                    try:
                        self.feed.save_jpeg(IMG_PATH)
                        image_path = IMG_PATH
                    except Exception as exc:
                        print("[web] snapshot failed: %s" % exc, flush=True)
                llm_text = ""
                for piece in llm.prompt(text, image_path=image_path, stream=True):
                    if piece:
                        llm_text += piece
                llm_text = llm_text.strip()
                print("[llm] answer in %.1fs: %r" % (time.time() - t0, llm_text[:160]), flush=True)
            except Exception as exc:
                print("[llm] failed: %s" % exc, flush=True)
                self._log("robot", "Ой, мозг не отвечает: %s" % exc)
                self._thinking = False
                continue
            self._thinking = False

            response_text, actions = self._split_answer(llm_text)
            if actions:
                self.command_actions(actions)
            print("[act] queued %d actions" % len(actions), flush=True)
            if response_text:
                self._log("robot", response_text)
                self._speaking = True
                try:
                    self._get_tts().say(response_text)
                except Exception as exc:
                    print("[tts] failed: %s" % exc, flush=True)
                finally:
                    self._speaking = False

    # ── motion primitives ────────────────────────────────────────────

    def _move(self, motion, speed, max_steps=None, interruptible=True):
        """Same as Picrawler.do_action(step=1) but abortable and length-limited."""
        c = self.crawler
        n = 0
        t0 = time.time()
        with self._servo_lock:
            c.move_list.stand_position = c.stand_position
            if motion in GAIT:
                c.stand_position = c.stand_position + 1 & 1
            for _step in (POSE_FRAMES.get(motion) or c.move_list[motion]):
                if interruptible and self._abort.is_set():
                    break
                if max_steps is not None and n >= max_steps:
                    break
                c.do_step(_step, speed=speed)
                n += 1
            if max_steps is not None and motion == "dance":
                try:
                    c.do_step(c.move_body_absolute(0, 0, 0), speed=speed)   # recentre body
                except Exception as exc:
                    print("[act] recentre failed: %s" % exc, flush=True)
        if motion == "dance":
            print("[act] dance %d steps in %.1fs%s" % (
                n, time.time() - t0, " (aborted)" if self._abort.is_set() else ""), flush=True)

    def _sit(self):
        try:
            self._move("sit", 50, interruptible=False)
        except Exception as exc:
            print("[act] sit failed: %s" % exc, flush=True)

    # ── music (ffplay) ───────────────────────────────────────────────

    def _resolve_music(self, name):
        """File name (no path) -> full path inside examples/musics, or None."""
        name = os.path.basename((name or "").strip())
        if not name or not name.lower().endswith(MUSIC_EXTS):
            return None
        path = os.path.join(MUSIC_DIR, name)
        return path if os.path.isfile(path) else None

    def _play_music(self, path, loop=False):
        self._stop_music()
        if not path:
            return False
        if shutil.which("ffplay"):
            cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                   "-volume", str(self._music_volume)]
            if loop:
                cmd += ["-loop", "0"]
            cmd.append(path)
        elif shutil.which("aplay") and path.lower().endswith(".wav"):
            cmd = ["aplay", "-q", path]
        else:
            print("[audio] no player for %s" % path, flush=True)
            return False
        try:
            self._audio_proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            print("[audio] play failed: %s" % exc, flush=True)
            return False
        self._music_name = os.path.basename(path)
        print("[audio] play %s (volume %d%s)" % (
            self._music_name, self._music_volume, ", loop" if loop else ""), flush=True)
        return True

    def _stop_music(self):
        proc = self._audio_proc
        self._audio_proc = None
        self._music_name = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def music_state(self):
        playing = self._audio_proc is not None and self._audio_proc.poll() is None
        return {"playing": self._music_name if playing else None, "volume": self._music_volume}

    def music_command(self, data):
        """Page music controls: {'name': 'x.mp3'} loops it, {'stop': true}, {'volume': 0..100}."""
        has_volume = data.get("volume") is not None
        if has_volume:
            try:
                vol = max(0, min(100, int(data.get("volume"))))
            except (TypeError, ValueError):
                raise ValueError("bad volume")
            self._music_volume = vol
            print("[audio] volume %d" % vol, flush=True)
        name = str(data.get("name") or "").strip()
        if name:
            path = self._resolve_music(name)
            if not path:
                raise ValueError("unknown music: %s" % name)
            self._play_music(path, loop=True)
            return self.music_state()
        if data.get("stop"):
            self._stop_music()
            print("[audio] stopped by page", flush=True)
            return self.music_state()
        if has_volume and self._audio_proc is not None and self._audio_proc.poll() is None and self._music_name:
            path = self._resolve_music(self._music_name)          # restart the track with the new volume
            if path:
                self._play_music(path, loop=True)
        return self.music_state()

    # ── continuous driving (D-pad) ───────────────────────────────────

    def web_move(self, direction):
        """Start or change continuous movement; keeps walking until stop."""
        direction = (direction or "").strip().lower()
        if direction == "stop":
            return self.web_stop()
        if direction not in DRIVE_PATTERNS:
            raise ValueError("unknown direction: %s" % direction)
        self._cmd_seq += 1
        self._drive_dir = None
        self._abort.set()
        self._drain_queue()
        self._wait_idle()
        self._abort.clear()
        self._drive_dir = direction
        print("[web] move: %s" % direction, flush=True)
        return direction

    def web_stop(self):
        """Stop driving/actions/music and sit."""
        self.command_actions(["stop"])
        print("[web] stop", flush=True)
        return True

    def _dance(self):
        """12 s leg dance + the mp3 chosen in the page dropdown."""
        c = self.crawler
        music = self._dance_music
        self._dance_music = None
        if music:
            self._play_music(music)
        t0 = time.time()
        taps = 0
        try:
            with self._servo_lock:
                c.move_list.stand_position = c.stand_position
                while time.time() - t0 < DANCE_SECONDS and not self._abort.is_set():
                    for side in DANCE_PATTERN:
                        if self._abort.is_set() or time.time() - t0 >= DANCE_SECONDS:
                            break
                        c.do_step(DANCE_LIFT[side], speed=DANCE_SPEED)
                        c.do_step(DANCE_DOWN, speed=DANCE_SPEED)
                        taps += 1
                c.do_step(DANCE_DOWN, speed=80)          # all feet down at the end
        finally:
            self._stop_music()
        print("[act] dance: %d taps in %.1fs%s" % (
            taps, time.time() - t0, " (aborted)" if self._abort.is_set() else ""), flush=True)

    def _drain_queue(self):
        try:
            while True:
                self.action_queue.get_nowait()
        except queue.Empty:
            pass

    def _wait_idle(self, timeout=5.0):
        t0 = time.time()
        while self._busy and time.time() - t0 < timeout:
            time.sleep(0.05)

    def command_actions(self, actions):
        """Replace running/queued motion with `actions`. The last command wins."""
        self._cmd_seq += 1
        self._drive_dir = None
        self._abort.set()
        self._drain_queue()
        self._wait_idle()
        self._abort.clear()
        for action in actions:
            self.action_queue.put(action)
        if not actions or actions[-1] not in HOLD_ACTIONS:
            self.action_queue.put("stop")       # always finish sitting

    def _expand(self, actions_str):
        """'forward*3, patrol, wave' -> flat list of known base actions."""
        out = []
        for tok in re.split(r"[,\n]", actions_str):
            t = tok.strip().lower().strip(". ")
            if not t:
                continue
            n = 1
            m = re.match(r"^(.+?)\s*[*x\u00d7]\s*(\d+)$", t)
            if m:
                t, n = m.group(1).strip(), max(1, min(int(m.group(2)), MAX_REPEAT))
            if t == "patrol":
                out.extend(PATROL)
            elif t == "stop":
                out.append("stop")
            elif t in self.ACTION_MAP:
                out.extend([t] * n)
            else:
                print("Unknown action: %s" % t, flush=True)
        return out[:MAX_ACTIONS]

    @staticmethod
    def _clean_answer(text):
        """Drop template placeholders the LLM sometimes echoes (e.g. 'ТЕКСТ_ОТВЕТА')."""
        drop = {"текст ответа", "response text", "response_text"}
        keep = []
        for line in text.splitlines():
            norm = re.sub(r"[\s*_`]+", " ", line.strip()).strip(" :.-*_").lower()
            if norm in drop:
                continue
            keep.append(line)
        return "\n".join(keep).strip()

    def _split_answer(self, text):
        result = re.split(r"ACTIONS\s*:", text.strip(), maxsplit=1, flags=re.IGNORECASE)
        response_text = self._clean_answer(result[0])
        actions = self._expand(result[1].strip()) if len(result) > 1 else []
        return response_text, actions

    def web_action(self, action_text, music=None):
        """Action from the web page; returns the number of queued steps."""
        actions = self._expand(action_text)
        if not actions:
            raise ValueError("unknown action: %s" % action_text)
        self._dance_music = self._resolve_music(music) if music else None
        if music and "dance" in actions and self._dance_music is None:
            print("[audio] unknown music: %r" % music, flush=True)
        self.command_actions(actions)
        self._log("app", action_text)
        print("[web] action: %s -> %d steps%s" % (
            action_text, len(actions),
            (" (music: %s)" % os.path.basename(self._dance_music)) if self._dance_music else ""), flush=True)
        return len(actions)

    def _action_handler(self):
        while self._running:
            d = self._drive_dir
            if d is not None:
                self._busy = True
                try:
                    for motion in DRIVE_PATTERNS[d]:
                        if self._drive_dir != d or not self._running or self._abort.is_set():
                            break
                        _, speed, max_steps = self.ACTION_MAP[motion]
                        self._move(motion, speed, max_steps)
                except Exception as exc:
                    print("[act] drive %s failed: %s" % (d, exc), flush=True)
                    self._drive_dir = None
                finally:
                    self._busy = False
                continue
            try:
                action = self.action_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy = True
            try:
                if action == "stop":
                    self._stop_music()
                    self._sit()
                elif action == "dance":
                    if not self._abort.is_set():
                        self._dance()
                elif action in self.ACTION_MAP and not self._abort.is_set():
                    motion, speed, max_steps = self.ACTION_MAP[action]
                    self._move(motion, speed, max_steps)
            except Exception as exc:
                print("[act] %s failed: %s" % (action, exc), flush=True)
            finally:
                self._busy = False


def main():
    cfg = load_config()
    robot = WebRobot(cfg)

    def _stop(signum, _frame):
        print("[web] signal %s, shutting down" % signum, flush=True)
        threading.Thread(target=robot.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    robot.start()
    print("[web] ready", flush=True)
    while robot._running:
        time.sleep(0.5)


if __name__ == "__main__":
    main()
