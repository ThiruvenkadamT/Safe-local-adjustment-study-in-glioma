# Safe local adjustment of shared prediction models under selective testing

Code, settings and saved predictions for the study "Safe local adjustment of shared prediction models under selective testing: a methodological study in glioma".

A model that is trained at several hospitals can predict a wrong average rate at a new hospital. A few local patients can correct this, but the correction can do harm when the local test is ordered selectively. This repository contains:

- federated training (FedAvg, FedProx, FedBN, SCAFFOLD) of MRI models that predict 1p/19q codeletion in IDH-mutant glioma, tested at a hospital group that was left out of training;
- the safe step, a single shift of all scores that is limited by what the local records allow;
- the comparison of the safe step with other ways of adjustment in glioma, and its test in 31 other patient groups (IMPACT and GUSTO-I).

The code is for research only. It is not a medical device.

## Contents

| Path | Content |
|---|---|
| `configs/` | Settings and seeds of every run, and the plan of the test in the 31 other groups |
| `data/` | Patient table, scanner table and download steps |
| `predictions/` | Saved scores of all trained models, so that the analyses run without a GPU |
| `src/safeadjust/` | Package: image preparation, networks, federated training, safe step, statistics |
| `training/` | Training scripts (GPU) |
| `analysis/` | Analysis scripts (CPU) |
| `tests/` | Checks of the safe step and an end-to-end test on synthetic scans |

## Setup

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The networks were trained with PyTorch 2.11.0 on NVIDIA Tesla T4 graphics processors. The analyses were run with the other versions in `requirements.txt`.

## Use of the safe step

```python
import numpy as np
from safeadjust.rule import safe_step, sigmoid

scores = np.random.default_rng(0).normal(0.5, 1, 100)  # log-odds of the shared model for local patients
# 20 consecutive patients: 3 known positive, 4 without a result and without a reason that proves a negative one
shift = safe_step(scores, positive=3, unknown=4, n=20, alpha=0.10)
adjusted = sigmoid(scores + shift)
```

A shift of 0 means that the local records do not justify a change.

## Analyses from the saved predictions

Put `impact.rda` and `gusto.rda` in `data/outside/` (see `data/README.md`), then:

```bash
bash run_analysis.sh
```

Each script can also be run alone, for example `python analysis/new_hospital.py`. All tables are written to `results/`. Only `multiple_testing.py` needs the tables of other scripts.

| Script | Question | Main output |
|---|---|---|
| `new_hospital.py` | How wrong is the average prediction at a new hospital? Also AUC, calibration, subgroups, local training | `new_hospital.csv` |
| `selective_testing.py` | How does the testing rule bias the local rate, and how many patients are needed? | `bias_by_reason.csv`, `planning.csv` |
| `adjust_glioma.py` | Primary analysis of adjustment, scored on separate patients | `adjust_glioma.csv` |
| `safe_step_glioma.py` | Safe step under six testing rules | `safe_step_glioma.csv` |
| `compare_methods.py` | Safe step and ten other methods on the same samples | `compare_methods.csv` |
| `break_even.py` | When does leaving out untested patients become worse than no adjustment? | `break_even.csv` |
| `real_missing_results.py` | Safe step with the real missing results of UTSW and UCSF | `real_missing_results.csv` |
| `secondary_adjustment.py` | Bayesian and other methods, net benefit, incomplete testing | `secondary_*.csv` |
| `few_patients.py` | Shift, fine-tuning or local training with the same patients | `few_patients.csv` |
| `clinical_references.py` | Images against age and tumor location; changed training rate; offset training | `clinical_references.csv` |
| `fixed_composition.py` | Changed training rate with a fixed number of patients from each hospital | `fixed_composition.csv` |
| `image_settings.py` | 31 image and training settings, with age and location as the reference | `image_settings.csv` |
| `multiple_testing.py` | Holm correction of the primary and secondary comparisons | `multiple_testing.csv` |
| `outside_groups.py` | Planned test of the unchanged rule in 31 other groups, 558 settings | `outside_groups.csv` |
| `exact_harm.py` | Exact chance of harm in the same groups | `exact_harm.csv` |
| `broken_assumptions.py` | Clustered patients, changed rate, wrongly recorded results | `broken_assumptions.csv` |

Expected values for a quick check:

| Value | Expected |
|---|---|
| Error of FedAvg at UCSF, UTSW and TCGA (points) | +28.8, -34.5, +1.8 |
| Error after a shift with 20 patients, all counted (`counted 1.0`), at the same groups | 6.6, 9.0, 9.2 |
| Safe step in the planned test: settings with a larger error in more than 10% of samples | 0 of 558, largest share 8.5% |
| Exact chance of harm of the safe step: largest value for error, log loss and Brier score | 7.3%, 7.3%, 7.6% |

All random numbers use fixed seeds. The analyses take about 16 minutes on two processor cores.

## Training

Download the scans and the BrainIAC weights (see `data/README.md`), then:

```bash
bash run_training.sh <folder with scans> <path of BrainIAC.ckpt>
PREDICTIONS_DIR=new_predictions bash run_analysis.sh
```

| Script | Runs |
|---|---|
| `training/main.py` | ResNet-18 with FedAvg, FedProx, FedBN and SCAFFOLD; pooled and local training; fixed ResNet-18 with logistic regression |
| `training/brainiac.py` | BrainIAC with fixed features, and with its last three layers trained by FedAvg |
| `training/comparisons.py` | Pooled network, local training for 30 passes, uses of 20 or 40 local patients, patients without a result |
| `training/clinical.py` | Age and tumor location, network on top of them, changed training rate, offset training, longer fine-tuning |
| `training/image_settings.py` | Sequences, region, intensity scaling, hand-made features, training settings, learning curves |

Every model is trained with 5 folds and 3 seeds. Each run is saved when it ends, and a stopped script continues where it ended. On a Tesla T4, `clinical.py` took 2.2 hours and `image_settings.py` 4.9 hours. New training on other hardware or library versions can change single scores slightly.

## Tests

```bash
pytest
```

The end-to-end test writes small synthetic scans, runs all five training scripts with short settings and summarizes the predictions. It takes about five minutes on two processor cores and needs no download.

## Citation

If you use this code or the saved predictions, please cite the associated paper:

> Safe local adjustment of shared prediction models under selective testing: a methodological study in glioma.

Please also cite the datasets and weights that you use: UCSF-PDGM, the UTSW glioma dataset, BraTS-TCGA-LGG, IMPACT, GUSTO-I and BrainIAC. Their references are in `data/README.md`.

## License

The code is released under the MIT License (see `LICENSE`). The tables in `data/` and `predictions/` are derived from the public datasets and keep the licenses of these datasets (see `data/README.md`).
