"""Network mode manager for PiCrawler: WiFi access point vs. local network.

Two modes, switched from the web page (dropdown + credentials):

  ap     - the Pi itself broadcasts the hotspot "Picrawler". Web login there
           is admin/admin (config.json). The WPA2 key of the hotspot itself
           defaults to "password" — the 802.11 standard rejects PSKs shorter
           than 8 characters, so a literal "admin" is impossible; it can be
           changed in the same dropdown (>= 8 chars).
           The phone connects to it and opens https://192.168.4.1:8443
           (the cert ships a fallback IP SAN for exactly that address).
  client - the Pi joins an existing home router network (SSID + password from
           the page). The address is whatever DHCP hands out; the status
           endpoint reports it.

Everything goes through NetworkManager (`nmcli`), which is the default backend
on Raspberry Pi OS Bookworm. hostapd is NOT needed: nm-device-wifi-1.ppp builds
a WPA2 hotspot with internal wpa_supplicant AP mode.

Security note: the AP password is stored in a root-owned nmconnection file
(chmod 600 by NM) and never written into this repo. A weak admin/admin is fine
for a kids' offline hotspot but should be changed once the robot touches a
network with anything sensitive on it.
"""
import json
import os
import re
import shutil
import subprocess
import threading

NM_CONNECTIONS_DIR = "/etc/NetworkManager/system-connections"
AP_PROFILE = "PiCrawler-AP"
STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "net_state.json")

DEFAULT_AP_SSID = "Picrawler"
# WPA2 requires PSK >= 8 chars, so the hotspot key is "password" (not "admin").
# The WEB SERVER login stays admin/admin as requested.
DEFAULT_AP_PASSWORD = "password"
AP_IP = "192.168.4.1"              # address of the hotspot side (dnsmasq hands out .100+)


def _run(args, timeout=20):
    """Run a command, return (rc, stdout+stderr text)."""
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError as exc:
        return 127, str(exc)
    except subprocess.TimeoutExpired:
        return 124, "timeout: %s" % " ".join(args[:3])


class NetManager:
    """Thread-safe wrapper around nmcli for the AP <-> client switch."""

    def __init__(self, ap_ssid=DEFAULT_AP_SSID, ap_password=DEFAULT_AP_PASSWORD):
        self._lock = threading.Lock()          # one operation at a time
        self._busy = False
        self.ap_ssid = ap_ssid or DEFAULT_AP_SSID
        self.ap_password = ap_password or DEFAULT_AP_PASSWORD
        self.nmcli = shutil.which("nmcli")
        self.last_error = None

    # ── helpers ──────────────────────────────────────────────────────

    def _wifi_device(self):
        rc, out = _run([self.nmcli, "-t", "-f", "DEVICE,TYPE", "device", "status"])
        if rc != 0:
            return None
        for line in out.splitlines():
            dev, _, typ = line.partition(":")
            if typ == "wifi":
                return dev
        return None

    def _ensure_ap_profile(self):
        """Create/update /etc/.../PiCrawler-AP.nmconnection (WPA2 hotspot)."""
        if len(self.ap_password) < 8:
            raise ValueError("AP password must be at least 8 characters (WPA2)")
        conn = "\n".join([
            "[connection]",
            "id=%s" % AP_PROFILE,
            "type=wifi",
            "autoconnect=false",
            "",
            "[wifi]",
            "mode=ap",
            # keyfile format: ':' is the field separator, drop it from the SSID
            "ssid=%s" % self.ap_ssid.replace(":", "-"),
            "",
            "[wifi-security]",
            "key-mgmt=wpa-psk",
            "psk=%s" % self.ap_password,
            "",
            "[ipv4]",
            "method=shared",
            "address1=%s/24" % AP_IP,
            "",
            "[ipv6]",
            "method=ignore",
            "",
        ]) + "\n"
        path = os.path.join(NM_CONNECTIONS_DIR, AP_PROFILE + ".nmconnection")
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(conn)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except OSError as exc:
            raise RuntimeError("cannot write AP profile: %s" % exc)
        rc, out = _run([self.nmcli, "connection", "reload"])
        if rc != 0:
            raise RuntimeError("nmcli reload failed: %s" % out)

    def _remember_mode(self, mode):
        try:
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                json.dump({"mode": mode}, f)
        except OSError:
            pass

    @staticmethod
    def _saved_mode():
        try:
            with open(STATE_PATH, encoding="utf-8") as f:
                return json.load(f).get("mode")
        except (OSError, ValueError):
            return None

    # ── public API ───────────────────────────────────────────────────

    def apply_mode(self, mode, ssid=None, password=None):
        """Switch now. mode='ap' or 'client'. Returns info dict or raises."""
        if not self.nmcli:
            raise RuntimeError("nmcli not found — install network-manager")
        mode = (mode or "").strip().lower()
        if mode not in ("ap", "client"):
            raise ValueError("unknown network mode: %s" % mode)
        if mode == "client":
            ssid = (ssid or "").strip()
            if not ssid:
                raise ValueError("SSID is required for client mode")
            if not (2 <= len(ssid) <= 32) or any(c in ssid for c in '"\\'):
                raise ValueError("bad SSID")
            password = password or ""
            if password and (len(password) < 8 or len(password) > 63):
                raise ValueError("WiFi password must be 8..63 characters")
        else:
            new_ssid = (ssid or "").strip()
            new_pw = password or ""
            if new_ssid:
                if not (2 <= len(new_ssid) <= 32) or any(c in new_ssid for c in '"\\'):
                    raise ValueError("bad AP name")
                self.ap_ssid = new_ssid
            if new_pw:
                if len(new_pw) < 8:
                    raise ValueError("AP password must be at least 8 characters (WPA2)")
                self.ap_password = new_pw

        with self._lock:
            self._busy = True
            try:
                dev = self._wifi_device()
                if not dev:
                    raise RuntimeError("no WiFi interface found")
                if mode == "ap":
                    self._ensure_ap_profile()
                    rc, out = _run([self.nmcli, "device", "connect", AP_PROFILE, "--", dev])
                    if rc != 0:
                        raise RuntimeError("AP start failed: %s" % out)
                else:
                    args = [self.nmcli, "device", "wifi", "connect", ssid, "--", dev]
                    if password:
                        args += ["passwd", password]
                    rc, out = _run(args, timeout=35)
                    if rc != 0:
                        raise RuntimeError("cannot join '%s': %s" % (ssid, out))
                self._remember_mode(mode)
                self.last_error = None
                return self.status(refresh=True)
            except Exception as exc:
                self.last_error = str(exc)
                raise
            finally:
                self._busy = False

    def restore_on_boot(self):
        """Re-apply the saved mode after service start (client needs reconnect)."""
        mode = self._saved_mode()
        if mode is None:
            return None                      # first boot: leave NetworkManager alone
        try:
            return self.apply_mode(mode)
        except Exception as exc:
            print("[net] restore '%s' failed: %s" % (mode, exc), flush=True)
            return None

    def scan(self, limit=12):
        """Visible WiFi networks (for the dropdown). Excludes hidden/empty SSIDs."""
        if not self.nmcli:
            return []
        rc, out = _run([self.nmcli, "-t", "-f", "SSID,SIGNAL,SECURITY", "device", "wifi", "list",
                        "--rescan", "yes"], timeout=25)
        if rc != 0:
            return []
        seen = {}
        for line in out.splitlines():
            parts = line.split(":")
            if len(parts) < 3:
                continue
            # nmcli escapes ':' inside SSIDs as '\:'
            m = re.match(r"^((?:[^:\\]|\\.)*)$", parts[0])
            ssid = (m.group(1) if m else "").replace("\\:", ":").replace("\\\\", "\\")
            if not ssid:
                continue
            try:
                signal = int(parts[1])
            except ValueError:
                signal = 0
            if ssid not in seen or signal > seen[ssid]["signal"]:
                seen[ssid] = {"ssid": ssid, "signal": signal,
                              "secured": bool(parts[2].strip())}
        nets = sorted(seen.values(), key=lambda n: -n["signal"])
        return nets[:limit]

    def local_ip(self):
        rc, out = _run(["hostname", "-I"])
        if rc != 0:
            return None
        for ip in out.split():
            if ":" not in ip:
                return ip
        return None

    def status(self, refresh=False):
        """Current mode + addresses. Cheap enough to call from /status polling."""
        st = {
            "mode": None,
            "ap_ssid": self.ap_ssid,
            "ip": None,
            "url": None,
            "clients": None,
            "connected_ssid": None,
            "busy": self._busy,
            "error": self.last_error,
            "nmcli": bool(self.nmcli),
        }
        if not self.nmcli:
            st["error"] = st["error"] or "nmcli not installed"
            return st
        rc, out = _run([self.nmcli, "-t", "-f", "NAME,TYPE", "connection", "show", "--active"])
        active = {}
        if rc == 0:
            for line in out.splitlines():
                name, _, typ = line.partition(":")
                active[name] = typ
        if AP_PROFILE in active:
            st["mode"] = "ap"
            st["ip"] = AP_IP
            st["url"] = "https://%s:8443" % AP_IP
            rc2, out2 = _run([self.nmcli, "-t", "-f", "ACTIVE:BSSID,SSID", "device", "wifi",
                              "list", "--rescan", "no"], timeout=10)
            if rc2 == 0:
                # every BSSID marked "in use" is a station associated with our AP
                st["clients"] = sum(1 for l in out2.splitlines()
                                    if l.startswith("yes:"))
        else:
            wifi = self._wifi_device()
            if wifi:
                rc3, ssid = _run([self.nmcli, "-t", "-f", "ACTIVE,SSID", "device", "wifi",
                                  "list", "--rescan", "no"], timeout=10)
                for line in (ssid or "").splitlines():
                    act, _, name = line.partition(":")
                    if act == "yes" and name:
                        st["connected_ssid"] = name.replace("\\:", ":")
                        break
            st["ip"] = self.local_ip()
            if st["connected_ssid"] or st["ip"]:
                st["mode"] = "client"
                if st["ip"]:
                    st["url"] = "https://%s:8443" % st["ip"]
            else:
                st["mode"] = "none"
        return st


if __name__ == "__main__":
    import sys
    nm = NetManager()
    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        for n in nm.scan(30):
            print("%-32s %3d %s" % (n["ssid"], n["signal"], "🔒" if n["secured"] else ""))
    elif len(sys.argv) > 2 and sys.argv[1] == "apply":
        print(nm.apply_mode(sys.argv[2]))
    else:
        print(json.dumps(nm.status(), indent=2, ensure_ascii=False))
