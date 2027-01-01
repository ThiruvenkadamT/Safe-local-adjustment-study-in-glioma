"""Write small random scans with the file names of the three datasets, for a test of the full pipeline.

The images hold noise and a bright sphere. Results from them have no meaning.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

SHAPE, VOXEL = (64, 64, 24), (-3.0, -3.0, 6.0)
ROOT = Path(__file__).resolve().parents[1]


def volumes(rng, codeleted):
    x = np.indices(SHAPE)
    center = [*rng.integers(24, 40, 2), 12]
    distance = (x[0] - center[0]) ** 2 + (x[1] - center[1]) ** 2 + (2 * (x[2] - center[2])) ** 2
    tumor = distance < 9**2
    brain = (x[0] - 32) ** 2 + (x[1] - 32) ** 2 < 28**2
    scans = [
        np.where(brain, 200 + 20 * rng.normal(size=SHAPE) + tumor * (a + 120 * codeleted), 0) for a in (60, 80, 90)
    ]
    return [s.astype(np.float32) for s in scans], tumor.astype(np.uint8) * 2


def file_names(site, pid):
    if site == "UCSF":
        stem = f"UCSF-PDGM-{int(pid):04d}"
        return [f"ucsf/{stem}_nifti/{stem}_{k}.nii.gz" for k in ("T1c", "T2", "FLAIR", "tumor_segmentation")]
    if site == "UTSW":
        names = ("brain_t1ce", "brain_t2", "brain_flair", "tumorseg_FeTS")
        return [f"utsw/BT{int(pid):04d}/{k}.nii.gz" for k in names]
    stem = f"tcga/TCGA-{pid}/TCGA-{pid}_2000.01.01"
    return [f"{stem}_{k}.nii.gz" for k in ("t1Gd", "t2", "flair", "GlistrBoost_ManuallyCorrected")]


def write(folder, patients_per_class=6, untested=3, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.read_csv(ROOT / "data" / "patients.csv", dtype={"pid": str})
    labeled = table[table.role == "labeled"].groupby(["site", "codeleted"]).head(patients_per_class)
    chosen = pd.concat([labeled, table[table.role == "untested"].groupby("site").head(untested)])
    for row in chosen.itertuples():
        scans, mask = volumes(rng, int(row.codeleted == 1) if row.role == "labeled" else 0)
        for array, name in zip([*scans, mask], file_names(row.site, row.pid)):
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(array, np.diag([*VOXEL, 1])), path)
    return len(chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--patients-per-class", type=int, default=6)
    args = parser.parse_args()
    print(write(args.folder, args.patients_per_class), "patients written to", args.folder)
