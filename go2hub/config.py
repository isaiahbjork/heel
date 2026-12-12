"""Settings, sport-command ids and the AES key reader.

The key never leaves this module except as the argument to the WebRTC driver:
no print, no log, no repr.
"""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

KEY_PATH = Path.home() / ".unitree_go2_aes.txt"
_HEX32 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{32}(?![0-9A-Fa-f])")

SPORT_TOPIC = "rt/api/sport/request"
TOPICS_STATE = ("rt/lf/sportmodestate", "rt/utlidar/robot_pose", "rt/lf/lowstate")
# Read-only extras, subscribed to look for Wi-Fi RSSI (none confirmed yet: UNVERIFIED).
TOPICS_EXTRA = ("rt/multiplestate", "rt/servicestate")
TOPIC_LIDAR = "rt/utlidar/voxel_map_compressed"


def read_aes_key(path: Path = KEY_PATH) -> str | None:
    """Return the 32-hex AES key from the key file, or None if absent."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    m = _HEX32.search(text)
    return m.group(0) if m else None


def sport_table(name: str) -> dict:
    """Sport api_id table. 'normal' = SPORT_CMD, 'mcf' = SPORT_CMD_MCF.

    Every command the hub sends (Damp 1001, BalanceStand 1002, StopMove 1003,
    StandUp 1004, StandDown 1005, RecoveryStand 1006, Move 1008) has the same
    id in both tables (unitree_webrtc_connect 2.4.1 constants.py), so the flag
    only matters if extra commands are added later.
    """
    from unitree_webrtc_connect.constants import SPORT_CMD, SPORT_CMD_MCF

    if name == "normal":
        return dict(SPORT_CMD)
    if name == "mcf":
        return dict(SPORT_CMD_MCF)
    raise ValueError(f"GO2HUB_SPORT_TABLE must be normal or mcf, got {name!r}")


# Contract action name -> sport command name.
ACTIONS = {
    "stand": "StandUp",  # 1004: legs extend and lock; follow with balance to walk
    "sit": "StandDown",  # 1005: lie down (the inverse of stand). Not 1009 Sit (the trick pose).
    "recovery": "RecoveryStand",  # 1006
    "balance": "BalanceStand",  # 1002
}
HUB_COMMANDS = ("Damp", "BalanceStand", "StopMove", "StandUp", "StandDown", "RecoveryStand", "Move")


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Caps:
    vx: float = field(default_factory=lambda: _f("GO2HUB_CAP_VX", 0.5))
    vy: float = field(default_factory=lambda: _f("GO2HUB_CAP_VY", 0.3))
    wz: float = field(default_factory=lambda: _f("GO2HUB_CAP_WZ", 1.0))


def mode_file():
    """Where the Plan only / Drive choice is remembered across restarts. Tests point GO2HUB_MODE_FILE elsewhere
    (12-12: a test hub overwrote the real file with "dry" and the next restart came up in Plan only)."""
    import os
    from pathlib import Path
    return Path(os.environ.get("GO2HUB_MODE_FILE") or Path.home() / ".go2hub_dimos_mode")
