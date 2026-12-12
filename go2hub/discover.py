"""Find the dog without a typed address.

Order: override (--robot-ip / GO2_IP) -> `unitree.lan` -> the library's
multicast scanner -> 192.168.12.1 (the dog's own Wi-Fi AP address, the library's
LocalAP constant; field mode, UNVERIFIED on the Air) -> the last good IP in ~/.go2hub_dog. A candidate counts
only if its WebRTC signaling port (9991, or 8081 on old firmware) accepts a
TCP connection. All read-only: DNS, a multicast query, a TCP connect.
"""
import logging
import socket
from pathlib import Path

log = logging.getLogger("go2hub.discover")

LAST_PATH = Path.home() / ".go2hub_dog"
SIGNAL_PORTS = (9991, 8081)
HOSTNAME = "unitree.lan"
AP_IP = "192.168.12.1"  # unitree_webrtc_connect webrtc_driver.py, WebRTCConnectionMethod.LocalAP


def signaling_open(ip: str, timeout=1.0) -> bool:
    for port in SIGNAL_PORTS:
        try:
            with socket.create_connection((ip, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _resolve(name: str) -> str | None:
    try:
        return socket.gethostbyname(name)
    except OSError:
        return None


def _multicast(timeout=2) -> list[str]:
    try:
        from unitree_webrtc_connect.multicast_scanner import discover_ip_sn

        return list(discover_ip_sn(timeout=timeout, device_type="Go2").values())
    except Exception as e:  # port 10134 busy, no multicast route, ...
        log.info("multicast scan failed: %s", type(e).__name__)
        return []


def load_last(path: Path = LAST_PATH) -> str | None:
    try:
        ip = path.read_text().strip()
        return ip or None
    except FileNotFoundError:
        return None


def save_last(ip: str, path: Path = LAST_PATH) -> None:
    try:
        path.write_text(ip + "\n")
    except OSError:
        pass


def find_dog(override: str | None = None, *, probe=signaling_open, resolve=_resolve, multicast=_multicast,
             last=load_last) -> tuple[str | None, str]:
    """Return (ip, source). source in override|hostname|multicast|ap|last|none."""
    if override:
        return override, "override"  # trusted as typed; connect() reports failures
    ip = resolve(HOSTNAME)
    if ip and probe(ip):
        return ip, "hostname"
    for ip in multicast():
        if probe(ip):
            return ip, "multicast"
    if probe(AP_IP):
        return AP_IP, "ap"
    ip = last()
    if ip and probe(ip):
        return ip, "last"
    return None, "none"
