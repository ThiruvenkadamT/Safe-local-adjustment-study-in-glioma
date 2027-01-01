"""Folders, settings and fixed constants."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PREDICTIONS = Path(os.environ.get("PREDICTIONS_DIR", ROOT / "predictions"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))

SITES = ["UCSF", "UTSW", "TCGA"]


def load_config(name):
    """Read configs/<name>.json, or any other JSON file given by its path."""
    path = Path(name) if str(name).endswith(".json") else ROOT / "configs" / f"{name}.json"
    return json.loads(path.read_text())


ANALYSIS = load_config("analysis")
# Chance of ATRX loss in codeleted (1) and intact (0) tumors, from published counts
ATRX_LOSS = {
    1: ANALYSIS["atrx_loss_codeleted"][0] / ANALYSIS["atrx_loss_codeleted"][1],
    0: ANALYSIS["atrx_loss_intact"][0] / ANALYSIS["atrx_loss_intact"][1],
}


def results_file(name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS / name
