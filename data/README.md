# Data

No scans are included. The analyses from the saved predictions need only the two files of the 31 other patient groups (section 3).

## 1. Tables in this folder

`patients.csv` has one row for each patient with an IDH-mutant glioma:

| Column | Meaning |
|---|---|
| `site`, `pid` | Hospital group and patient number of the dataset |
| `role` | `labeled`: used in the study; `untested`: no 1p/19q result; `excluded`: relative codeletion with an unclear diagnosis |
| `codeleted` | 1: codeleted, 0: intact |
| `recorded_status` | 1p/19q result as recorded in the dataset |
| `grade`, `age` | WHO grade and age in years |
| `atrx_lost` | ATRX alteration in the tumor (TCGA only) |

| Group | Labeled | Codeleted | Untested | Excluded |
|---|---|---|---|---|
| UCSF | 97 | 13 | 4 | 2 |
| UTSW | 140 | 63 | 36 | 0 |
| TCGA | 53 | 13 | 0 | 0 |

UCSF labels follow the final WHO 2021 diagnosis, with intact tumors taken from the 1p/19q result. UTSW labels are the 1p/19q results of the dataset table. TCGA labels are the published molecular subtypes.

`utsw_scanners.csv` holds the scanner maker and field strength of the UTSW patients.

`../predictions/tumor_location.csv` and `../predictions/image_features.csv` hold the location, size and hand-made image features that were measured on the scans.

## 2. Scans (only for training)

Put all scans below one folder. The scripts find the files by their names, so the folder structure inside is free.

| Group | Dataset | License | Files used for each patient |
|---|---|---|---|
| UCSF | UCSF-PDGM, The Cancer Imaging Archive, doi: 10.7937/tcia.bdgf-8v37; paper doi: 10.1148/ryai.220058 | CC BY 4.0 | `*_T1c`, `*_T2`, `*_FLAIR`, `*_tumor_segmentation` |
| UTSW | UT Southwestern glioma dataset, The Cancer Imaging Archive; paper doi: 10.1038/s41597-026-07274-4 | CC BY 4.0 | `brain_t1ce`, `brain_t2`, `brain_flair`, `tumorseg_FeTS`, `rtumorseg_manual_correction` |
| TCGA | BraTS-TCGA-LGG, The Cancer Imaging Archive, doi: 10.7937/K9/TCIA.2017.GJQ7R0EF; paper doi: 10.1038/sdata.2017.117 | CC BY 3.0 | `*_t1Gd`, `*_t2`, `*_flair`, `*_GlistrBoost_ManuallyCorrected`, `*_GlistrBoost` |

All files are NIfTI (`.nii` or `.nii.gz`). The path of each file must contain the patient number of the dataset (`UCSF-PDGM-0004`, `BT0003`, `TCGA-CS-4942`).

The runs of the study used these copies:

- UCSF: Kaggle dataset `rukiyeaydn/ucsf-pdgm-filtered`
- UTSW: Kaggle dataset `angatroshan/utsw-glioma`
- TCGA: Hugging Face dataset `MedOtter/BraTS-TCGA` at revision `adbd2a9ec15b665e2bb0105fcc08d25aa9069aae`. To download it:

```bash
python -c "from safeadjust.scans import download_tcga; download_tcga('scans/tcga')"
```

TCGA ATRX results and ages come from cBioPortal (TCGA lower-grade glioma).

**BrainIAC weights.** Follow "Model Checkpoints" at https://github.com/AIM-KannLab/BrainIAC and download `BrainIAC.ckpt` (345 MB); paper doi: 10.1038/s41593-026-02202-6. The ImageNet weights of ResNet-18 are downloaded by torchvision at the first run.

## 3. IMPACT and GUSTO-I

Both datasets are part of public R packages and are not copied here. Put the two files in `data/outside/`, or give another folder with `--data` or the variable `OUTSIDE_DATA`.

| Data | Patients and groups | Outcome | Source |
|---|---|---|---|
| IMPACT (traumatic brain injury) | 11,022 in 15 studies | Death at 6 months | `data/impact.rda` of the R package metamisc 0.4.0 |
| GUSTO-I (acute myocardial infarction) | 40,830 in 16 regions | Death at 30 days | `data/gusto.rda` of the R package predtools 0.0.5 |

```bash
mkdir -p data/outside
git clone https://github.com/cran/metamisc
git -C metamisc checkout d0bb31976b9999e2b326d2ff5f23619c91b6108a
git clone https://github.com/cran/predtools
git -C predtools checkout 778adec1d77a64e23aabe95bab9db841a1f8413a
cp metamisc/data/impact.rda predtools/data/gusto.rda data/outside/
```

References: IMPACT doi: 10.1371/journal.pmed.0050165; GUSTO-I doi: 10.1056/NEJM199309023291001.
