"""Locations and checks for the distributed analysis files."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "private_cache"


def verify_files(folder, paths, expected, *, normalize=False):
    digest = hashlib.sha256()
    for name in sorted(paths):
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Invalid study path " + name)
        data = path.read_bytes()
        if normalize:
            data = data.replace(b"\r\n", b"\n")
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected study files in {folder}")
    return len(paths)


def validate():
    if not __debug__:
        raise RuntimeError("Run Python without -O or -OO.")
    files = [ROOT / "models/hashes.json", *RESULTS.rglob("*.csv")]
    for name in ("extension/observed", "validation/observed", "crosscheck", "replay"):
        folder = ROOT / name
        files.extend(folder.glob("*.csv"))
        files.append(folder / "status.json")
    paths = [p.relative_to(ROOT).as_posix() for p in files]
    return verify_files(ROOT, paths, "955ab670b8cd0402cc492116d71fb1a86fdd5855132c6b42fa8685f1ece66e0b")


def inputs():
    if len(sys.argv) != 1:
        raise SystemExit(
            "Run without path arguments. Place both annual files under data/ in this package."
        )
    validate()
    if not DATA.is_dir() or not DATA.resolve().is_relative_to(ROOT):
        raise SystemExit("Place the 2021 and 2022 annual files under data/ in this package.")
    if any(not p.resolve().is_relative_to(DATA.resolve()) for p in DATA.rglob("*")):
        raise SystemExit("Use local copies of the annual files in data/.")
    return DATA


def save_results(name, status, tables):
    """Write aggregate tables separately from private predictions and reference inputs."""
    folder = OUTPUT / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    if not folder.resolve().is_relative_to(ROOT):
        raise ValueError("Invalid model output directory")
    if status["success"]:
        for filename, contents in tables.items():
            path = folder / filename
            if path.parent != folder or path.suffix != ".csv":
                raise ValueError("Invalid aggregate filename")
            path.write_text(contents, encoding="utf-8", newline="")
    (folder / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return folder


def prediction_cache():
    folder = CACHE / "rankings"
    candidates = list(folder.glob("*/all_V10_G_0L.npy"))
    if not candidates:
        return None
    return max(candidates, key=lambda f: f.stat().st_mtime).parent
