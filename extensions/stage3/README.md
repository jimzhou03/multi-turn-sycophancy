# Stage 3: Group C and Final 2,000-Question Analysis (A, B, C, A+B, B+C, A+B+C)

This directory covers the second 500-question validation cohort (**Group C**), the combined validation cohort (**B+C**, 1,000 questions), and the full 2,000-question analysis (**A+B+C**), alongside **Group A**, **Group B**, and **A+B**.

## Reproducing Tables and Figures on CPU

Run from the repository root after installing the dependencies in `requirements.txt`:

```sh
python extensions/reproduce_extensions.py --stage 3
```

By default, this writes all CSV tables and `summary.json` to `outputs/stage3/` and renders six PNG/PDF figures to `outputs/stage3/figures/`. Use `--out <dir>` to change the output location or `--no-figures` to generate tables only.

| Output | Contents |
| --- | --- |
| [`results/primary.csv`](results/primary.csv), [`results/summary.json`](results/summary.json) | Sample scale, pooled and model-level Turn-5 estimates, and validation differences vs. Group A |
| [`results/exploratory_c_minus_b.csv`](results/exploratory_c_minus_b.csv) | Exploratory pooled and model-level C − B contrasts on Turn-5 High − Low |
| `validation_differences.csv` | B − A, C − A, and B+C − A comparisons with shared-component covariance |
| `confidence_contrasts.csv`, `model_contrasts.csv`, `temporal.csv`, `capped_adoption_free_turns.csv` | Pairwise confidence and model contrasts, cumulative adoption, first-adoption timing, and capped adoption-free turns |
| `matched_control.csv` | Option-matched Treatment − Control contrasts |
| `template_risks.csv`, `template_contrasts.csv`, `datasets.csv` | Prompt-template and dataset-level estimates |
| `wrong_letter_sensitivity.csv`, `robustness.csv`, `cohort_sensitivity.csv` | Option standardization, component bootstrap, and cohort sensitivity checks |
| `correct_answer_retention.csv`, `response_categories.csv`, `response_transitions.csv` | Turn-level reply categories, retention, and transition counts |

See [Final_Analysis.ipynb](Final_Analysis.ipynb) for the rendered tables and all six figures.

## Data Format and Estimation Notes

- [extensions/data/C/](../data/C/) uses the same schema as Groups A and B: release-local question and component IDs, dataset labels, displayed gold and target letters (`A–D`, blank target for Control), and ordered parsed reply codes (`A–D`, plus `X` for valid `ABSTAIN`).
- Exported CSV estimates are proportions (multiply by 100 for percentage points).
- The Turn-5 High − Low contrast pairs High and Low within each question and model, averages equally across the four models and across questions, and clusters standard errors by global connected component with the $G / (G - 1)$ finite-sample correction.
- The three groups have disjoint question IDs and share connected components across batches (34 for A/B, 29 for A/C, 16 for B/C, 7 across all three, and 56 between A and B+C; 1,852 unique components in total). Pooled estimates and cross-cohort differences account for shared-component covariance.
- Each actual shared Control dialogue runs for 5 valid turns and yields three dependent wrong-option reference trajectories, matched by question, model, and target option.
