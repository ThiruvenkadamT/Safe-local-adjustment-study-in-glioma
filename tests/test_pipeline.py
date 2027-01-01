"""End-to-end test on small synthetic scans: all training scripts, then the scripts that summarize predictions."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from make_synthetic_scans import write

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(folds=3, seeds=[0], rounds=1, local_epochs=1, pretrained=False)
CHANGES = {
    "main": dict(n_slices=2, size=32),
    "brainiac": dict(size=32, width=24, mlp_width=48, layers=4, heads=2),
    "comparisons": dict(
        n_slices=2, size=32, local_training_epochs=1, fine_tuning_epochs=1, local_patients=[6, 8], draws=1
    ),
    "clinical": dict(n_slices=2, size=32, fine_tuning_epochs=[1], local_patients=[6, 8], draws=1),
    "image_settings": dict(n_slices=2, size=32),
}


def run(script, *arguments, **environment):
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, **environment}, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic")
    write(path / "scans", patients_per_class=9)
    for name, change in CHANGES.items():
        config = json.loads((ROOT / "configs" / f"{name}.json").read_text()) | SMALL | change
        if name == "image_settings":
            networks = config["networks"]
            config["networks"] = {k: networks[k] for k in ("base", "t2flair", "crop96", "open6", "prox1")}
        (path / f"{name}.json").write_text(json.dumps(config))
        run(
            f"training/{name}.py",
            "--scans",
            path / "scans",
            "--config",
            path / f"{name}.json",
            "--work",
            path / "work",
            "--out",
            path / "predictions",
        )
    return path


def test_predictions_are_complete(folder):
    table = pd.read_csv(folder / "predictions" / "main.csv.gz")
    assert table.logit.notna().all()
    assert table.method.nunique() == 4 * 4 + 1 + 3 + 1 + 6
    tested = table[(table.split == "test") & (table.method == "fedavg_all")]
    assert not tested.duplicated(["site", "pid"]).any() and len(tested) == 54


def test_no_patient_of_the_new_hospital_is_used_in_training(folder):
    table = pd.read_csv(folder / "predictions" / "clinical.csv.gz")
    for site in ("UCSF", "UTSW", "TCGA"):
        left = table[(table.method == f"fedavg_left_{site}") & (table.site == site)]
        assert len(left) == 3 * 18


@pytest.mark.parametrize("script", ["new_hospital", "clinical_references", "image_settings"])
def test_summary_scripts(folder, script):
    run(f"analysis/{script}.py", PREDICTIONS_DIR=str(folder / "predictions"), RESULTS_DIR=str(folder / "results"))
    table = pd.read_csv(folder / "results" / f"{script}.csv")
    assert len(table) and table.error.notna().all()
