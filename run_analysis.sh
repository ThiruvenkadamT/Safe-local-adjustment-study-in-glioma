#!/usr/bin/env bash
# All analyses from the saved predictions. CPU only. Tables are written to results/.
# Needs data/outside/impact.rda and data/outside/gusto.rda for the last three scripts (see data/README.md).
set -euo pipefail
cd "$(dirname "$0")"

for script in new_hospital selective_testing adjust_glioma safe_step_glioma compare_methods break_even \
              real_missing_results secondary_adjustment few_patients clinical_references fixed_composition \
              image_settings multiple_testing outside_groups exact_harm broken_assumptions; do
    echo "== ${script}"
    python "analysis/${script}.py"
done
