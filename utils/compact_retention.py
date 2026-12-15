"""Atomic publication of native training coverage receipts."""
from pathlib import Path
import json
import os

def atomic_write_json(path: os.PathLike | str, payload: dict) -> str:
    """Write ``payload`` as JSON to ``path`` via a temp file + rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return str(path)
