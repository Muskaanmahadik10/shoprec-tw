# Dataset card

## 1. Interaction data: UCI Online Retail II

| | |
|---|---|
| Source | https://archive.ics.uci.edu/dataset/502/online+retail+ii (Daqing Chen, London South Bank University) |
| Licence | **CC BY 4.0**. Redistribution and adaptation are allowed with attribution, which this card provides |
| Citation | Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D |
| Downloaded | 10 Dec 2026 by `python -m shoprec.data` |
| `online_retail_ii.zip` SHA-256 | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` (checked when the raw file is downloaded and parsed; cached processed files are reused without re-hashing) |
| `online_retail_II.xlsx` SHA-256 | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |
| Content | Every order line of a UK-based online gift and homeware retailer, 1 Dec 2009 to 9 Dec 2011. Columns: invoice, stock code, description, quantity, timestamp, unit price (GBP), customer id, country |

**Why this dataset.** It needed four properties: timestamps (for forward-in-time evaluation), stable customer ids
(personalisation), real product titles (search), and a clear licence.

| Dataset | Rejected because |
|---|---|
| RetailRocket | Product properties are hashed, so there are no titles to search. CC BY-NC-SA |
| Amazon Reviews 2023 | No explicit licence for redistribution |
| H&M | Kaggle competition rules, non-commercial |

Online Retail II has all four properties.

**Known biases.**
- Many customers are wholesalers who buy in bulk, so "customer" is closer to "shop account" than "shopper".
- About 90 % of revenue is from the UK.
- The catalog is gifts and homeware only (no electronics).
- The last two months before Christmas behave very differently from the rest of the year. The test window
  (10 Nov to 9 Dec 2011) is exactly that peak, and it is the main source of drift (see README, decay).

### Cleaning (each rule's row count is in `results/data_summary.json` and in the README)

1. The two Excel sheets overlap on 1-9 Dec 2010, so those days are taken from the second sheet only. The
   data-contract test `test_overlapping_sheet_days_not_double_counted` guards it.
2. Remove cancellations: invoice numbers starting with "C".
3. Remove lines with non-positive quantity or price.
4. Remove non-product codes (postage, carriage, bank charges, Amazon fees, manual adjustments, test lines). A
   product code is 5 digits plus up to 2 letters.
5. Build the catalog from every valid sale, guest checkouts included:
   - Title: the most frequent description per stock code.
   - Price: the median unit price.
   - first_seen: the first sale date.
6. Remove guest checkouts (no customer id) from the interaction table.
7. Remove exact duplicate lines (same invoice, code, quantity, price and customer).

**Known gap in rule 4 (found in the Docker smoke test, left unfixed).** A few service lines use 5-digit codes, so
the pattern keeps them: NEXT DAY CARRIAGE (23444, 79 lines) and PACKING CHARGE (23574, 14 lines), i.e. 93 of 776,573
clean lines (0.01 %). Two web-shop voucher/mug codes are in the catalog with no customer lines. Fixing it would shift
every reported number slightly and need a full re-run, so it is listed as the first data fix for a next version
(a description deny-list on top of the code pattern). The effect on the results is negligible at this size, but
these items can appear in search results and, rarely, in recommendations.

### Leakage audit (point-in-time features)

Every feature is computed by `RecState.fit(tx, catalog, cutoff)` from rows with `ts < cutoff` only.
`tests/test_recsys.py::test_point_in_time_future_rows_change_nothing` proves this: deleting every row after the cutoff
leaves every feature and score unchanged.

| Feature or field | Status | Why |
|---|---|---|
| ALS / EASE / item-kNN scores, popularity 7/28/365 d, trend, user recency and frequency, price ratio | used | computed as of the cutoff |
| Item `first_seen` / age | used, recomputed per cutoff | the catalog's global `first_seen` is **not** used as a feature, because it would reveal future launches |
| Items first sold on or after the cutoff | **excluded** from candidates | they did not exist yet. Their share of the labels is reported as "unreachable" |
| Catalog title (most frequent description over the whole data) | used for search only | a product's name is metadata a shop has at launch. It does not encode purchases |
| Catalog table itself (built from all rows: title, median price, first_seen) | used by the recommender **only as the list of product codes** | `test_catalog_metadata_does_not_reach_features` scrambles every other catalog column, and drops products never sold before the cutoff, and checks features and scores are unchanged. Search titles are not time-aware; that is accepted, since search is evaluated on a fixed catalog |
| Future popularity, total lifetime sales, customer's final country | **rejected** | not knowable at prediction time |
| Cancellations / returns after the cutoff | **rejected** | future information |
| Repeat purchases | out of scope (buy-again surface) | removed from both candidates and labels |

**Train/test de-duplication.** Labels are only items a customer had **never** bought before the cutoff, and
candidates never include previously bought items. So no (customer, item) pair in a test label appears in that
customer's training history. `test_fold_labels_are_new_items_only` and `test_never_recommends_seen_or_future_items`
check this.

## 2. zh-TW product titles: GENERATED, not real listings

No real Taiwanese e-commerce catalog with a clear licence was available. The zh-TW titles are produced by
`shoprec.text.translate_title`:

- A **rule-based glossary translation** of the English titles.
- The glossary is `data/translation/glossary_zh_tw.tsv`: 745 rows, 741 distinct source phrases after normalisation.
- **It was drafted with an AI assistant and has not been reviewed by a native speaker.**

Rules:
- Phrases are matched before words, longest first.
- Quantity patterns ("SET OF 3", "PACK OF 72") become 3入組 / 72入.
- Function words are dropped.
- Design and character names (SPACEBOY, REGENCY, SUKI) stay in English, as they often do in Taiwanese shops.

The result reads like keyword-stacked marketplace titles (超大購物袋紅色復古圓點). It does not read like edited copy.

- Coverage: on average 75 % of a title's content words are translated, and 38 % of titles are fully translated
  (`results/search.json → translation_coverage`).
- Known translation bug: a number written as a word breaks the quantity pattern. "PACK OF SIX LED TEA LIGHTS"
  becomes 入 SIX LED 小蠟燭 (1 of 4,707 titles). Left unfixed for the same reason as the service lines above.
- Variants: a few entries deliberately use the variant characters 燭臺 / 檯燈, so the 台/臺 handling is tested in both
  directions.

**Consequence for the results.** Search quality on real listings would differ, because real titles are richer and
noisier. The comparison between systems is fair, though: every system sees the same titles.

## 3. Search query set: written for this project

`data/queries/search_queries.jsonl` holds 143 queries:
- 61 % zh, 31 % en, 8 % mixed.
- 10 types: exact, attribute, synonym, 臺/台 variant, full-width, simplified, typo, mixed-language, stock code, and
  out-of-catalog.

All were written by hand (with an AI assistant) by looking at product families in the catalog, before any dense
model was run. Every third query is dev (tuning), the rest are test.

**Labels are rules, not clicks.** Each query has `must` regular expressions over the original English title and
stock code (grade 2) and optional `family` expressions (grade 1, right family but wrong model). The rules are applied
to the full catalog, so the labels do not depend on what any system retrieved (no pooling bias).

The materialised labels are checked in as `data/queries/qrels.tsv`. A test fails if the file and the rules disagree.

**Limitations.**
- The queries were written by one person who knows the catalog, not taken from a query log.
- Per-type counts are small (2-24 test queries per type).
- The rules can miss relevant products whose English title uses an unexpected word.
- Out-of-catalog queries have no labels; only their "returned nothing" rate is reported.

## 4. Embedding model

The dense model is `intfloat/multilingual-e5-small` (MIT licence), run on CPU with the "query: " / "passage: "
prefixes. `notebooks/colab_large_encoder.ipynb` repeats the search evaluation with a larger encoder on a Colab GPU and
writes `results/search_colab_*.json`. Those runs are optional: nothing in the README depends on them.
