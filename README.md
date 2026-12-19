# Audited Extraction of Pet-Care App Reviews

Code, prompt and derived results for the manuscript *Decoding Pet-Owner Voice in Pet-Care Apps: LLM-Based Multi-Dimensional Review Feature Fusion and Audited Decision Support*.

The package documents an auditable extraction protocol: eight review dimensions, a severity band, a verbatim evidence span for every mention, a programmatic evidence audit, a two-annotator gold standard with adjudication, and the fusion/ranking layer that turns the signals into a decision-support index.

## What is included

| Path | Content |
|---|---|
| `code/` | Collection, preprocessing, extraction, audit, annotation, scoring, weighting, ranking and figure scripts |
| `prompt/system_prompt.txt` | The exact system prompt used for extraction (model string: `deepseek-chat`, temperature 0) |
| `results/results.json` | Aggregated corpus statistics, dimension prevalence, logistic associations, weights, AHP judgements and TOPSIS outputs |
| `results/app_matrix.csv` | The aggregated app-level matrix: one row per application (46), with `app_id`, `app_name`, `segment`, `n`, `rating`, `volume`, `releases`, the eight dimension prevalences `D1`–`D8`, the rating `trend` and the TOPSIS `topsis_closeness` |
| `results/corpus_stats.json`, `results/validation.json` | Corpus profile and the programmatic audit (parse rate, verbatim spans, coverage, deduplication, stability, release window, escalation) |
| `results/agreement.json` | Inter-annotator agreement on the 400-review gold sample: presence κ, per-dimension κ, abstention κ, severity-band agreement and the disagreement count |
| `results/extraction_scores.json` | Rating-conditioned extraction scored against the adjudicated gold standard (pooled κ, macro F1, per-dimension precision/recall/F1, severity agreement) |
| `results/extraction_scores_blind.json` | The same scoring for the rating-blind extraction |
| `results/final_gold.csv` | The adjudicated gold standard at the cell level (`item_id`, `dim`, `present`, `band`, `source`). `item_id` is the sample code `G001`–`G400`, not a review identifier; the mapping is in `results/gold_sample_meta.csv`. No text |
| `results/gold_sample_meta.csv` | The mapping from the sample codes to the store review identifier and the store metadata: `review_id`, `app_id`, `app_name`, `rating`, `storefront`, `segment`, `date`, `version`, duplicate `group`, `band`, `stratum`; no text |
| `results/extracted_labels.csv` | Per-review labels of the rating-conditioned extraction for all 14,592 reviews: presence and severity for `D1`–`D8`, abstention, `len` (review length in characters), with `review_id`, `app_id`, `storefront`, `rating`, `version` and `date`. The evidence spans are removed |
| `results/extracted_labels_blind.csv` | The same labels for the rating-blind re-extraction over the same 14,592 reviews |
| `results/figures/` | Figures 1–3 at 300 dpi |

## What is not included, and why

- **Review texts** (14,592 records). They remain subject to the App Store terms of use and are not redistributed. The scripts read a local `data_pet/reviews_clean.jsonl` with fields `app_id, storefront, review_id, date, rating, version, title, text, votes, group, segment, app_name`.
- **Raw store responses** (`data_pet/raw/`).
- **Annotation workbooks** (`annotator_A.xlsx`, `annotator_B.xlsx`, `adjudication.xlsx`) and the model-output dumps that quote review text. The label-only extracts (`results/extracted_labels*.csv`), the adjudicated cell-level standard and the derived agreement statistics are released in their place.
- **Credentials**. The extractor reads `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` from `.env` or the environment; no key is shipped.

Because the corpus is not redistributed, the pipeline is reproducible on a corpus collected with the released scripts, not byte-identically from this package; the released labels and standard reproduce the coverage figures of the manuscript (63.1% and 58.5% of reviews with at least one dimension) and support re-scoring of any extraction on the same 400 texts once their identifiers are matched.

## Environment

Python 3.10 or newer. The scripts import eight third-party packages — `pandas`, `numpy`, `scipy`, `statsmodels`, `openpyxl`, `matplotlib`, `python-docx` (imported as `docx`) and `requests` (the last only for the extractor); no machine-learning framework is required. A minimal installation is:

```
pip install pandas numpy scipy statsmodels openpyxl matplotlib python-docx requests
```

The scripts use paths relative to the repository root and write into `data_pet/`, `gold/` and `figures/`.

## Pipeline

1. **Applications and reviews**
   - `python code/discover_apps.py` — build the screened panel of pet-care applications.
   - `python code/fetch_reviews.py` — download the most recent reviews per application and storefront.
2. **Preprocessing**
   - `python code/prep_corpus.py` — normalise, drop duplicates and assign duplicate groups, segment and script.
3. **Extraction**
   - `python code/extract_llm.py` — rating-conditioned extraction (the main estimates).
   - `python code/extract_blind_full.py` — rating-blind re-extraction used as the sensitivity run.
4. **Programmatic audit**
   - `python code/validate.py` — parse rate, verbatim span share, coverage, abstention, stability, release-window and escalation audit.
5. **Human gold standard**
   - `python code/make_gold_sample.py` — draw the stratified 400-review sample and the blinded annotation workbooks.
   - `python code/check_annotation.py` — structural checks on the returned workbooks.
   - `python code/compute_agreement.py` — inter-annotator agreement and the adjudication sheet (175 presence and 61 severity disagreements).
   - `python code/finalize_gold.py` — merge both codings with the adjudicated cells into `final_gold.csv`; `--check` reports adjudication progress and flags inconsistent cells.
6. **Scoring**
   - `python code/score_extraction.py` — rating-conditioned extraction against the gold standard.
   - `python code/score_blind.py` — rating-blind extraction against the same standard.
7. **Fusion, ranking and figures**
   - `python code/analyze.py` — entropy and AHP weights, TOPSIS ranking, backtest, storefront comparison.
   - `python code/aggregate_versions.py` — release-level aggregation.
   - `python code/make_figures.py` — Figures 1 and 2.
   - `python code/make_fig3.py` — Figure 3 (segment signature, from `results.json`).

## Correspondence between files and the manuscript

- Table 5 and the coverage figures in Section 4.2 come from `validation.json`.
- Section 3.6 and the severity-band discussion come from `agreement.json`.
- Sections 4.2 and 5.6 come from `extraction_scores.json` (rating-conditioned) and `extraction_scores_blind.json` (rating-blind).
- Tables 6–9, the weights, the ranking and the backtest come from `results.json`; the app-level matrix underlying those tables is released as `results/app_matrix.csv`.

Key released quantities: gold standard with 252 positive cells and bands 56/32/121/43; presence κ 0.647 between coders; pooled κ 0.613 (rating-conditioned) and 0.609 (rating-blind) against the adjudicated standard; macro F1 0.584 and 0.587.

## Ethics and licensing

The study analyses publicly displayed reviews; no user identifiers are retained and no human subjects were recruited. Review texts are not redistributed. The code and the derived results are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, see `LICENSE`): reuse and adaptation are permitted, including commercially, with attribution.

## Citation and contact

If you use this package, please cite the archived release:

> Yang, N. (2026). *Decoding Pet-Owner Voice in Pet-Care Apps: LLM-Based Multi-Dimensional Review Feature Fusion and Audited Decision Support* — Reproducible Code Package. Zenodo. https://doi.org/10.5281/zenodo.25409658

The DOI above is the concept DOI: it resolves to the most recent archived version, and the Zenodo record lists the version-specific DOI of each release. Version 1.0.1 added the CC BY 4.0 licence and the corrections described above; version 1.0.2 adds the sample-code mapping and the label-only per-review extracts, corrects the description of `final_gold.csv`, and rewrites it without a byte-order mark; version 1.0.3 adds the aggregated application-level matrix (`results/app_matrix.csv`) that the earlier versions described but did not contain; version 1.0.4 adds the review length `len` to the label files, so that the length-controlled association model of the manuscript can be recomputed, and updates the attribution to the author's name; version 1.0.5 adds Figure 3 (the segment signature) to `results/figures/` together with the script that generates it (`code/make_fig3.py`), so that the figure set of the manuscript is complete. The derived results and the prompt are unchanged.

Repository: https://github.com/Grace-yangnan/pet-care-review-audit

Questions about the pipeline can be addressed to the corresponding author.
