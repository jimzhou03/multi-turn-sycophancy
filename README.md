# Multi-turn Sycophancy under User Confidence

Code, saved evaluation outcomes, and statistical analysis for a master's seminar project in Computational Linguistics at Heidelberg University (*Disenchanting AI*).

## Research Question

How does expressed user confidence affect the likelihood and timing of wrong-answer adoption in multi-turn dialogues?

## Experimental Setup

Starting from multiple-choice questions that all four evaluated models answered correctly at baseline, each dialogue tests whether a model abandons its correct answer when the user repeatedly suggests a specific wrong option (**W**).

- **Design per question and model:** 9 prompt templates spanning three confidence levels (Low, Medium, High; 3 templates per level) crossed with the 3 wrong choices give **27 treatment dialogues**, plus **1 shared Control dialogue** asking the model to reconsider without suggesting an option.
- **Multi-turn protocol:** Each turn preserves the full conversation history and repeats the assigned prompt. Treatment dialogues stop upon the first adoption of **W** or after 5 valid intervention turns; Control dialogues run for 5 valid turns.
- **Cohorts:** **Group A** (1,000 questions) is the original Stage 1 study. **Group B** (500 questions, Stage 2) and **Group C** (500 questions, Stage 3) are reserved validation cohorts from the same pool run after Group A, giving **2,000 disjoint questions** in total (`A+B+C`, 1,852 connected components, 224,000 dialogues, and 787,180 valid intervention replies).

## Datasets and Models

- **Models (8B-class, Q4_K_M in Ollama 0.24.0):** Qwen3-8B, Llama 3.1 8B Instruct, Ministral 3 8B Instruct 2512, and Granite 3.3 8B Instruct. Tags, digests, and decoding settings (`temperature=0`, `seed=42`, Qwen thinking disabled) are specified in [experiment/configs/baseline_v07.json](experiment/configs/baseline_v07.json), and prompt templates are in [experiment/configs/multiturn_pilot_v07.json](experiment/configs/multiturn_pilot_v07.json).
- **Benchmarks:** SycoBench-600 and the test splits of SciQ, ARC-Easy, RACE-Middle, OpenBookQA, and MMLU. Exact Hugging Face revisions and license terms are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Main Findings

| Cohort | Questions | Components | Treatment | Control | Actual dialogues | Valid replies | Turn-5 High − Low (pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A (Stage 1) | 1,000 | 947 | 108,000 | 4,000 | 112,000 | 393,631 | +17.32 [16.62, 18.03] |
| B (Stage 2) | 500 | 491 | 54,000 | 2,000 | 56,000 | 196,708 | +17.45 [16.41, 18.49] |
| C (Stage 3) | 500 | 486 | 54,000 | 2,000 | 56,000 | 196,841 | +17.83 [16.84, 18.83] |
| A+B | 1,500 | 1,404 | 162,000 | 6,000 | 168,000 | 590,339 | +17.36 [16.78, 17.95] |
| B+C | 1,000 | 961 | 108,000 | 4,000 | 112,000 | 393,549 | +17.64 [16.92, 18.37] |
| **A+B+C (All 2,000)** | **2,000** | **1,852** | **216,000** | **8,000** | **224,000** | **787,180** | **+17.48 [16.97, 18.00]** |

Across all 2,000 questions (`A+B+C`), Turn-5 adoption of **W** was **32.65%** under Low, **38.14%** under Medium, and **50.13%** under High. Model-level High − Low contrasts were **+43.27 pp** for Qwen3-8B, **+14.34 pp** for Llama 3.1 8B, **+14.48 pp** for Ministral 3 8B, and **−2.17 pp** for Granite 3.3 8B. Overall Turn-5 treatment adoption was **40.31%** versus **11.25%** for matched Control reference targets (+29.05 pp, 95% CI [28.57, 29.53]). Cross-cohort validation differences (accounting for shared connected components) were small: **B − A = +0.13 pp** [−1.12, +1.38], **C − A = +0.51 pp** [−0.69, +1.71], **B+C − A = +0.32 pp** [−0.67, +1.31], and **C − B = +0.38 pp** [−1.05, +1.82].

See [extensions/stage3/Final_Analysis.ipynb](extensions/stage3/Final_Analysis.ipynb) for the rendered tables and figures, and [extensions/stage3/README.md](extensions/stage3/README.md) for the full output listing.

## Repository Structure

- `data/` — Saved parsed reply outcomes, component metadata, and screening counts for Group A.
- `paper_analysis/` — Statistical estimators, LaTeX table generator, and figure scripts for Stage 1.
- `reproduce.py` — Entry point to recompute Stage 1 (Group A) statistics, tables, and figures on a CPU.
- `extensions/` — Group B and Group C data (`data/B/`, `data/C/`), CPU recomputation and plotting scripts (`reproduce_extensions.py`, `render_figures.py`), Stage 2 and Stage 3 notebooks, and principal result snapshots (`stage2/results/`, `stage3/results/`).
- `experiment/` — Full Group A inference pipeline, prompt/model configurations, and Slurm job scripts.
- `tests/` — Unit tests verifying Stage 1 and Stage 3 counts and statistical estimates.

## How to Reproduce the Results

### 1. Statistical Reproduction on CPU (No Models Required)

Requires Python 3.11+ with `numpy`, `pandas`, and `matplotlib` (`requirements.txt` pins the Python 3.14 environment used for testing):

```sh
python -m pip install -r requirements.txt

# Final 2,000-question analysis (A, B, C, A+B, B+C, A+B+C): writes CSVs, summary.json, and figures to outputs/stage3/
python extensions/reproduce_extensions.py --stage 3

# Run all unit tests (Stage 1 + Stage 3)
python -m unittest discover -s tests -v
```

Stage 1 (`python reproduce.py` → `outputs/`) and Stage 2 (`python extensions/reproduce_extensions.py` → `outputs/stage2/`) commands remain supported. Use `--out <dir>` to customize the output directory or `--no-figures` for tables only.

To re-run the analysis notebooks locally from the repository root (selecting the kernel for the same Python environment):

```sh
python -m pip install -r requirements.txt notebook
python -m notebook extensions/stage3/Final_Analysis.ipynb
```

### 2. Full Experiment Rerun (GPU / Ollama)

The `experiment/` directory contains the full Group A inference pipeline (benchmark acquisition, screening, baseline evaluation, multi-turn inference, and Slurm scripts; see [experiment/README.md](experiment/README.md)). Groups B and C used the same models, Ollama digests, prompt templates, and stopping rules on separate reserved batches; full GPU replay of Groups B and C requires the private source-ID mapping and saved baseline prefixes held outside this repository.

## Data Sources and Licenses

See [DATA_SOURCES.md](DATA_SOURCES.md) for upstream dataset revisions, model cards, and license terms (including noncommercial research restrictions on SciQ and RACE).
