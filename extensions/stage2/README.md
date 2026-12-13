# Stage 2: Reserved-Sample Validation (Group B and A+B)

This directory contains the 500-question reserved validation cohort (**Group B**) and the 1,500-question pooled analysis (**A+B**) alongside the original Stage 1 study (**Group A**, 1,000 questions). Global connected-component IDs preserve cross-group dependencies (34 shared components between A and B).

## Summary of Turn-5 High − Low Results

| Sample | Role | Questions (Components) | Low | Medium | High | High − Low (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Original Stage 1 | 1,000 (947) | 32.68% | 38.12% | 50.00% | +17.32 pp [16.62, 18.03] |
| B | Reserved-sample validation | 500 (491) | 32.72% | 38.08% | 50.17% | +17.45 pp [16.41, 18.49] |
| A+B | Supplementary cumulative | 1,500 (1,404) | 32.69% | 38.11% | 50.05% | +17.36 pp [16.78, 17.95] |

The direct validation difference **B − A** on Turn-5 High − Low is **+0.13 pp** (95% CI [−1.12, +1.38]), accounting for the 34 shared components.

## Reproducing Tables and Figures on CPU

Run from the repository root after installing the dependencies in the root `requirements.txt`:

```sh
python extensions/reproduce_extensions.py
```

By default, the CLI writes all statistical tables to `outputs/stage2/` and renders six PNG/PDF figures to `outputs/stage2/figures/`. Use `--out <dir>` to change the output directory, `--no-figures` to export tables only, or `python extensions/render_figures.py` to redraw figures from existing CSVs.

| Main output | Contents |
| --- | --- |
| [`summary.json`](results/summary.json), [`primary.csv`](results/primary.csv) | Sample scale, pooled and model-level Turn-5 results, and pooled B − A comparison |
| `validation_differences.csv` | B − A comparisons with shared-component covariance |
| `confidence_contrasts.csv`, `model_contrasts.csv`, `temporal.csv` | Confidence and model contrasts, cumulative adoption, and first-adoption timing |
| `matched_control.csv` | Matched Treatment − Control comparisons |
| `template_risks.csv`, `template_contrasts.csv`, `datasets.csv` | Prompt-template and dataset-level results |
| `robustness.csv`, `cohort_sensitivity.csv` | Component pairs bootstrap and sensitivity checks |

The rendered [notebook](Reserved_Sample_Analysis.ipynb) displays the core tables and all six figures. To re-run it locally, follow the [Jupyter instructions](../../README.md#1-statistical-reproduction-on-cpu-no-models-required) from the repository root.

## Data Format and Units

- `extensions/data/B/` provides opaque question/component IDs, dataset labels, gold and target option letters, and ordered parsed reply codes (`A–D`, plus `X` for valid `ABSTAIN`), using the same models, Ollama digests, prompt templates ([multiturn_pilot_v07.json](../../experiment/configs/multiturn_pilot_v07.json)), and stopping rules as Group A ([experiment/README.md](../../experiment/README.md)).
- Exported CSV estimates are proportions (multiply by 100 for percentage points). Each actual shared Control dialogue yields three dependent wrong-option reference trajectories.
- See [DATA_SOURCES.md](../../DATA_SOURCES.md) for benchmark and model license terms.
