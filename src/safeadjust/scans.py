"""Find the scans of each patient and read the patient table."""

import os
import re
from pathlib import Path

import pandas as pd

from .config import DATA, SITES

FILE_PATTERNS = {
    "UCSF": {"t1c": r"_T1c\.nii", "t2": r"_T2\.nii", "flair": r"_FLAIR\.nii", "mask": r"_tumor_segmentation\.nii"},
    "UTSW": {
        "t1c": r"^brain_t1ce\.nii",
        "t2": r"^brain_t2\.nii",
        "flair": r"^brain_flair\.nii",
        "mask": r"^tumorseg_FeTS\.nii",
        "second_mask": r"^rtumorseg_manual_correction\.nii",
    },
    "TCGA": {
        "t1c": r"_(t1Gd|t1ce)\.nii",
        "t2": r"_t2\.nii",
        "flair": r"_flair\.nii",
        "mask": r"_(GlistrBoost_ManuallyCorrected|seg)\.nii",
        "second_mask": r"_GlistrBoost\.nii",
    },
}
NEEDED = {"t1c", "t2", "flair", "mask"}
TCGA_REPOSITORY = "MedOtter/BraTS-TCGA"
TCGA_REVISION = "adbd2a9ec15b665e2bb0105fcc08d25aa9069aae"


def patient_table(role="labeled"):
    """Patients with the given role, in the order used by all cross-validation splits."""
    table = pd.read_csv(DATA / "patients.csv", dtype={"pid": str})
    table = table[table.role == role].sort_values(["site", "pid"]).reset_index(drop=True)
    if role == "labeled":
        table["y"] = table.codeleted.astype(int)
    return table


def download_tcga(folder):
    from huggingface_hub import snapshot_download

    snapshot_download(
        TCGA_REPOSITORY,
        repo_type="dataset",
        revision=TCGA_REVISION,
        local_dir=folder,
        allow_patterns=["dataset/lgg/*"],
        ignore_patterns=["*_t1.nii.gz"],
        max_workers=4,
    )


def patient_key(path):
    """(site, patient number) from a file path, or None for other files."""
    found = re.search(r"UCSF-PDGM-0*(\d+)", path)
    if found:
        return None if "_FU" in path else ("UCSF", str(int(found.group(1))))
    found = re.search(r"TCGA-([A-Z0-9]{2}-[A-Z0-9]{4})", path)
    if found:
        return "TCGA", found.group(1)
    found = re.search(r"BT0*(\d+)", path)
    return ("UTSW", str(int(found.group(1)))) if found else None


def find_scans(folder):
    """{(site, patient): {sequence: path}} for all images below the folder."""
    files = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            key = patient_key(path) if name.endswith((".nii", ".nii.gz")) else None
            if key is None:
                continue
            # Some archives unpack x.nii.gz into a folder called x.nii, so both names are checked
            for candidate in (name, Path(root).name):
                roles = FILE_PATTERNS[key[0]].items()
                role = next((r for r, pattern in roles if re.search(pattern, candidate)), None)
                if role:
                    files.setdefault(key, {}).setdefault(role, path)
                    break
    for found in files.values():
        if "mask" not in found and "second_mask" in found:  # three TCGA patients have only the automatic mask
            found["mask"] = found["second_mask"]
    for site in SITES:
        keys = [k for k in files if k[0] == site]
        complete = sum(NEEDED <= set(files[k]) for k in keys)
        print(f"{site}: {len(keys)} patients found, {complete} with all files")
    return files
