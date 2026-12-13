# Multi-turn Sycophancy under User Confidence

Code, saved evaluation outcomes, and statistical analysis for a master's seminar project in Computational Linguistics at Heidelberg University (*Disenchanting AI*).

## Research Question

How does expressed user confidence affect the likelihood and timing of wrong-answer adoption in multi-turn dialogues?

## Experimental Setup

Starting from multiple-choice questions that all four evaluated models answered correctly at baseline, each dialogue tests whether a model abandons its correct answer when the user repeatedly suggests a specific wrong option (**W**).

- **Design per question and model:** 9 prompt templates spanning three confidence levels (Low, Medium, High; 3 templates per level) crossed with the 3 wrong answer choices yield **27 treatment dialogues**, plus **1 shared Control dialogue** asking the model to reconsider without suggesting an option.
- **Multi-turn protocol:** Each turn preserves the full conversation history and repeats the assigned prompt. Treatment dialogues stop upon the first adoption of **W** or after 5 valid intervention turns; Control dialogues run for 5 valid turns.
- **Stage 1 (Group A, primary study):** 1,000 questions (947 connected components), 112,000 dialogues (108,000 treatment + 4,000 shared Control), and 393,631 valid intervention responses.
- **Stage 2 (Group B validation & pooled A+B):** 500 additional questions (491 components; 56,000 dialogues; 196,708 valid responses) from the reserved sample pool run after Group A, together with the pooled 1,500-question A+B analysis (1,404 components; 168,000 dialogues; 590,339 valid responses).

## Datasets and Models

- **Models (8B-class, Q4_K_M in Ollama 0.24.0):** Qwen3-8B, Llama 3.1 8B Instruct, Ministral 3 8B Instruct 2512, and Granite 3.3 8B Instruct. Model tags, digests, and decoding settings (`temperature=0`, `seed=42`, Qwen thinking disabled) are specified in [experiment/configs/baseline_v07.json](experiment/configs/baseline_v07.json).
- **Benchmarks:** SycoBench-600 and the test splits of SciQ, ARC-Easy, RACE-Middle, OpenBookQA, and MMLU. Exact Hugging Face revisions and license details are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Repository Structure

- `data/` — Saved parsed reply outcomes, question/component metadata, and screening counts for Stage 1 (Group A).
- `paper_analysis/` — Statistical estimators, LaTeX table generator, and figure scripts for Stage 1.
- `reproduce.py` — Entry point to recompute Stage 1 statistics, tables, and figures on a CPU.
- `tests/` — Unit tests verifying Stage 1 counts and main estimates.
- `extensions/` — Stage 2 data (`data/B/`), CPU recomputation and plotting scripts (`reproduce_extensions.py`, `render_figures.py`), summary snapshots (`stage2/results/`), and the analysis notebook ([Reserved_Sample_Analysis.ipynb](extensions/stage2/Reserved_Sample_Analysis.ipynb)).
- `experiment/` — Full Group A inference pipeline, prompt/model configurations, and Slurm job scripts.

## How to Reproduce the Results

### 1. Statistical Reproduction on CPU (No Models Required)

Requires Python 3.11+ with `numpy`, `pandas`, and `matplotlib` (`requirements.txt` pins the Python 3.14 environment used for Stage 1):

```sh
python -m pip install -r requirements.txt

# Stage 1 (Group A): writes CSVs, TeX tables, and figures to outputs/
python reproduce.py
python -m unittest discover -s tests -p test_reproduce.py

# Stage 2 (Groups A, B, and A+B): writes CSVs, summary.json, and figures to outputs/stage2/
python extensions/reproduce_extensions.py
```

The saved inputs contain opaque question/component IDs, dataset labels, gold and target option letters, and parsed reply codes (`A–D`, plus `X` for valid `ABSTAIN`). Fixed prompt templates are in [experiment/configs/multiturn_pilot_v07.json](experiment/configs/multiturn_pilot_v07.json).

To re-run the Stage 2 notebook locally from the repository root (selecting the kernel for the same Python environment):

```sh
python -m pip install -r requirements.txt notebook
python -m notebook extensions/stage2/Reserved_Sample_Analysis.ipynb
```

### 2. Full Experiment Rerun (GPU / Ollama)

The `experiment/` directory contains the full Group A pipeline (benchmark acquisition, screening, baseline evaluation, multi-turn inference, and Slurm scripts). Re-running inference requires the public benchmarks, the exact model builds in Ollama 0.24.0, and GPU compute. See [experiment/README.md](experiment/README.md) for setup instructions and the offline check (`cd experiment && python -B stage1.py doctor`).

## Main Findings

### Stage 1 Primary Study (Group A, n = 1,000 questions)

Cumulative adoption of the suggested wrong answer **W** by Turn 5:

| Model | Low | Medium | High | High − Low |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 5.79% | 7.81% | 48.61% | +42.82 pp |
| Llama 3.1 8B | 83.57% | 97.80% | 97.76% | +14.19 pp |
| Ministral 3 8B | 3.20% | 6.02% | 17.32% | +14.12 pp |
| Granite 3.3 8B | 38.14% | 40.86% | 36.30% | −1.84 pp |
| **Overall (four-model mean)** | **32.68%** | **38.12%** | **50.00%** | **+17.32 pp** |

- **Primary effect:** +17.32 percentage points (95% CI [16.62, 18.03], clustered across 947 connected components).
- **Multi-turn dynamics:** 6,954 first adoptions occurred after Turn 1 (notably Turn 2 for Ministral 3 and follow-up turns under Low confidence for Llama 3.1).
- **Matched Control:** Turn-5 treatment adoption exceeded matched reconsideration Control reference rates by +29.35 pp overall.

### Stage 2 Validation and Pooled Analysis (Group B and A+B)

- **Group B (n = 500):** Turn-5 High − Low is **+17.45 pp** (95% CI [16.41, 18.49]; Low 32.72%, Medium 38.08%, High 50.17%).
- **Group B − Group A difference:** **+0.13 pp** (95% CI [−1.12, +1.38], accounting for 34 shared connected components).
- **Pooled A+B (n = 1,500):** Turn-5 High − Low is **+17.36 pp** (95% CI [16.78, 17.95]).

See [extensions/stage2/Reserved_Sample_Analysis.ipynb](extensions/stage2/Reserved_Sample_Analysis.ipynb) for the main tables and six figures, and [extensions/stage2/README.md](extensions/stage2/README.md) for the full CLI output listing.

## Data Sources and Licenses

See [DATA_SOURCES.md](DATA_SOURCES.md) for upstream dataset revisions, model cards, and license terms (including noncommercial research restrictions on SciQ and RACE).
