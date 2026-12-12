"""6-digit pairing code for motion. Kept in ~/.go2hub_code (chmod 600,
outside the repo). Reused across restarts so a paired phone keeps working;
`--new-code` rotates it."""
import os
import re
import secrets
from pathlib import Path

CODE_PATH = Path(os.environ.get("GO2HUB_CODE_FILE", Path.home() / ".go2hub_code"))  # env: test hubs only


def load_or_create(path: Path = CODE_PATH, new: bool = False) -> str:
    if not new:
        try:
            code = path.read_text().strip()
            if re.fullmatch(r"\d{6}", code):
                os.chmod(path, 0o600)
                return code
        except FileNotFoundError:
            pass
    code = f"{secrets.randbelow(10**6):06d}"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(code + "\n")
    os.chmod(path, 0o600)
    return code
