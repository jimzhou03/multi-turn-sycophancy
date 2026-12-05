# Saved outcomes for CPU reproduction

These derived files contain only the completed v0.7 Stage 1 Group A study. The input unit in `dialogues.csv.gz` is one actual intervention dialogue. Stable release-local question and component identifiers join the inputs.

| File | Rows | Fields and use |
|---|---:|---|
| `dialogues.csv.gz` | 112,000 | Model, release-local question ID, prompt ID, designated wrong letter (empty for Control), and the ordered parsed reply symbols. A–D are option letters and X is valid ABSTAIN. Sequence length is the number of valid intervention replies. |
| `components.csv` | 1,000 | Release-local question and connected-component IDs, dataset, displayed gold letter, formal shard, and two historical-exposure flags. Component membership supports clustered inference. The displayed gold letter supports response classification and comparisons standardized across gold positions. |
| `screening.csv` | 6 | Existing counts by dataset for source items, exclusions, review holdouts, eligible baselines, common-correct items, pilot exclusions, and the formal sampling frame. The Group A column is counted from `components.csv`. |

During export, the reply counts and all 120,000 derived treatment and shared-Control first-event records were checked against the frozen results. Three wrong-letter references derive from each actual Control dialogue. The release preserves the frozen component order used by the seeded bootstrap.

Question text, options, passages, baseline replies, raw response JSON, prompt histories, exact runtime and logs are held separately by the author. The archived parsed symbols support the statistical calculations and terminal classes. Verifying the parser against the original response bytes and full per-request audit requires the original archive. The screening totals document the original screening and baseline pool, while independently repeating that process requires the source datasets and model evaluation.
