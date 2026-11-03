"""Small CPU-only utilities; no dependencies on earlier Chaos Canyon experiments."""

import hashlib, json
from pathlib import Path
import numpy as np


def apply(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_skyfall_arrays(path, sh_degree=1):
    """Read all fields explicitly, avoiding legacy GaussianModel.load_ply side effects."""
    from plyfile import PlyData

    p = PlyData.read(path, mmap="r")["vertex"].data
    n = len(p)

    def columns(names):
        return np.stack([p[k] for k in names], axis=1).astype(np.float32)

    rest_names = sorted(
        (k for k in p.dtype.names if k.startswith("f_rest_")),
        key=lambda k: int(k.rsplit("_", 1)[1]),
    )
    if len(rest_names) != 3 * ((sh_degree + 1) ** 2 - 1):
        raise ValueError("Unexpected SH layout")
    arrays = {
        "_xyz": columns(["x", "y", "z"]),
        "_features_dc": columns([f"f_dc_{k}" for k in range(3)])[:, None, :],
        "_features_rest": columns(rest_names)
        .reshape(n, 3, -1)
        .transpose(0, 2, 1)
        .copy(),
        "_opacity": p["opacity"].astype(np.float32)[:, None],
        "_scaling": columns([f"scale_{k}" for k in range(3)]),
        "_rotation": columns([f"rot_{k}" for k in range(4)]),
        "filter_3D": (
            p["filter_3D"].astype(np.float32)[:, None]
            if "filter_3D" in p.dtype.names
            else np.zeros((n, 1), np.float32)
        ),
    }
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite Gaussian field")
    if (np.linalg.norm(arrays["_rotation"], axis=1) < 1e-8).any():
        raise ValueError("Invalid rotation quaternion")
    return arrays
