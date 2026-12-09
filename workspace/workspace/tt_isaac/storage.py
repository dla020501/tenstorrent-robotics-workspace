"""Atomic, persistent progress shared by the web server and device worker."""
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("TT_ISAAC_DATA", ROOT / "outputs" / "tt_isaac")).resolve()


def device_lock_path(device_id=0):
    """Physical device exclusion must survive output/model profile changes."""
    directory=Path(os.environ.get('TT_ISAAC_DEVICE_LOCK_DIR',ROOT/'outputs'/'tt_isaac')).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    return directory/f'device-{device_id}.lock'


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def progress(stages, message):
    write_json(DATA / "development.json", {
        "updated_at": now(), "message": message, "stages": stages,
    })
