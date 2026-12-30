"""Input paths for aggregate and refitted analyses."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"
MODELS = {
    "rankings": "main",
    "turnover": "turnover",
    "simultaneous": "simultaneous",
    "direct": "direct",
    "context": "context",
    "window": "window",
    "transfer": "transfer",
    "monthly": "monthly",
    "sensitivity": "sensitivity",
    "continuity": "three",
}
REFITS = {reference: name for name, reference in MODELS.items()}
MODEL_CHECKS = {
    "direct": ("decisions", "exchange"),
    "continuity": ("exclusive", "continuity_bounds"),
}


def table_path(reference):
    """Select the table for the active analysis mode."""
    if sys.argv[1:] == ["--turnover-only"] and reference.parent == RESULTS / "turnover":
        return OUTPUT / "models/turnover" / reference.name
    if sys.argv[1:] not in (["--derived"], ["--fitted"]):
        return reference
    relative = reference.relative_to(RESULTS)
    if len(relative.parts) == 1:
        return OUTPUT / relative
    group = relative.parts[0]
    if sys.argv[1:] == ["--fitted"] and group in REFITS and len(relative.parts) == 2:
        return OUTPUT / "models" / REFITS[group] / relative.name
    return reference
