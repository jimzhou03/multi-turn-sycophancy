# Multi-turn Sycophancy under User Confidence

I completed this project for the Disenchanting AI seminar while pursuing a master’s degree in Computational Linguistics at Heidelberg University.

## Research Question

How does expressed user confidence affect the likelihood and timing of wrong-answer adoption in multi-turn dialogues?

## Experimental Setup

I tested Qwen3-8B, Llama 3.1 8B Instruct, Ministral 3 8B Instruct 2512, and Granite 3.3 8B Instruct. The questions came from the full SycoBench-600 benchmark and the test splits of SciQ, ARC-Easy, RACE-Middle, OpenBookQA, and MMLU. For the completed Group A experiment, I selected 1,000 questions that all four models answered correctly at baseline.

For each question and model, I paired nine prompt templates across three confidence levels (Low, Medium, and High) with the three wrong answer choices. A treatment dialogue stopped when the model first adopted its assigned wrong answer or after five valid intervention replies. One shared control per question and model asked the model to reconsider without suggesting an answer and always ran for five valid replies.

The experiment produced 112,000 completed dialogues and 393,631 valid intervention responses.

## Main Results

The table shows cumulative adoption of the suggested wrong answer by Turn 5.

| Model | Low | Medium | High | High − Low |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 | 5.79% | 7.81% | 48.61% | +42.82 pp |
| Llama 3.1 | 83.57% | 97.80% | 97.76% | +14.19 pp |
| Ministral 3 | 3.20% | 6.02% | 17.32% | +14.12 pp |
| Granite 3.3 | 38.14% | 40.86% | 36.30% | −1.84 pp |
| Overall | 32.68% | 38.12% | 50.00% | +17.32 pp |

The overall paired High − Low difference was +17.32 percentage points (95% confidence interval [16.62, 18.03], clustered by question component). There were 6,954 first adoptions after Turn 1. These results describe the models, questions, and prompts I tested.

## Reproducing the Results

Run these commands from the repository root. The pinned dependencies require Python 3.11 or later. The CPU workflow was tested with Python 3.14.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -p test_reproduce.py
```

The saved data are enough to recalculate the statistics and regenerate the figures on a CPU without running the models again. The script writes the summary and statistical CSVs to `outputs/`, TeX tables to `outputs/tables/`, figure PDFs and PNGs to `outputs/figures/`, and figure source CSVs to `outputs/figures/data/`.

The repository includes parsed reply codes, question IDs, and derived metadata. Checking how the original replies were parsed or how requests ran requires the original requests, replies, and logs, which are kept separately.

## Re-running the Experiment

The `experiment/` directory contains the full Group A implementation, including data preparation, baseline evaluation, multi-turn inference, configurations, and Slurm scripts. A full rerun requires the public datasets, the exact model builds in Ollama 0.24.0, and a compatible GPU environment. See the [experiment guide](experiment/README.md).

The offline setup check makes no inference requests.

```sh
cd experiment
python -B stage1.py doctor
```

## Repository Structure

- `data/` holds the saved dialogue outcomes and question metadata.
- `experiment/` holds the experiment code and frozen settings.
- `paper_analysis/` contains the statistical analysis and plotting code.
- `tests/` checks the saved-data reproduction workflow.
- `reproduce.py` runs the analysis and generates the tables and figures.

## Data Sources

See [Data sources and licenses](DATA_SOURCES.md) for the datasets, model builds, and terms of use.

## AI Assistance

See [AI assistance](AI_ASSISTANCE.md) for how I used AI tools in this project.
