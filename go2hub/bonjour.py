"""Advertise the hub as _go2hub._tcp on the LAN (python-zeroconf)."""
import os
import socket

from zeroconf import IPVersion, ServiceInfo
from zeroconf.asyncio import AsyncZeroconf


# Address used only to pick the outgoing interface when the dog's IP is unknown (UDP connect, no packet sent).
# Override with GO2HUB_LAN_PROBE (e.g. your router) if the Mac has no default route.
DEFAULT_PROBE = os.environ.get("GO2HUB_LAN_PROBE", "10.255.255.255")


def lan_ip(probe: str | None = None) -> str:
    """Local address of the interface that routes to `probe` (no packet sent)."""
    probe = probe or DEFAULT_PROBE
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((probe, 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Advert:
    def __init__(self, port: int, probe_ip: str | None, mode: str):
        host = socket.gethostname().split(".")[0]
        self.info = ServiceInfo(
            "_go2hub._tcp.local.",
            f"go2hub on {host}._go2hub._tcp.local.",
            addresses=[socket.inet_aton(lan_ip(probe_ip))],
            port=port,
            properties={"path": "/ws", "v": "1", "mode": mode},
            server=f"{host}.local.",
        )
        self.zc = None

    async def start(self):
        self.zc = AsyncZeroconf(ip_version=IPVersion.V4Only)
        await self.zc.async_register_service(self.info, allow_name_change=True)

    async def stop(self):
        if self.zc:
            await self.zc.async_unregister_service(self.info)
            await self.zc.async_close()
