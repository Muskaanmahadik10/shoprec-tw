# Problem statement and ship criteria

Written on 10 Dec 2026, before the full experiment was run. What I had seen by then: the data summary, a BM25-only
sanity run over all queries (to check every query has relevant products), and one tiny smoke run of the recommender
(16 ALS factors, 20 trees) used to check that the code runs. The criteria below were not changed after the full run.
This is a portfolio project on public data. It has no real users and no live traffic.

## 1. The business decisions

An online gift and homeware shop (the data is a real UK online retailer's 2009-2011 order lines) wants two features
for its Taiwanese storefront:

1. **A "you may also like" carousel** on the home page. It shows 20 products the customer has **not** bought before.
   Repeat purchases are a separate "buy again" feature and are out of scope here.
2. **Product search that works in Traditional Chinese and English.** Taiwanese shoppers type 臺 or 台, full-width
   digits from a phone keyboard, simplified characters, mainland vocabulary (餐巾纸, 钥匙扣) and English design
   names mixed with Chinese.

For each feature the decision is: ship the new model, or keep the simple one that already exists (a popularity list
for the carousel, a keyword (BM25) index for search).

## 2. ML tasks and metrics

| Surface | ML task | Primary metric (one) | Secondary |
|---|---|---|---|
| Carousel | Rank the products a customer has not bought, as of a cutoff date, so that the ones they buy in the next 28-30 days come first | **Recall@20** on new-to-user products, per customer, averaged | nDCG@20, MAP@20, HitRate@20, catalog coverage, popularity bias, cold-start slices |
| Search | Rank products for a query in zh-TW, English or mixed | **nDCG@10** with graded labels (2 = right product, 1 = right family, wrong model) | MRR@10, zero-result rate, family-confusion rate, per language and per query type |

Evaluation is **forward in time** only. Models see only invoices before the cutoff, and labels come from the
following window. Validation cutoff: 29 Sep 2011. Test cutoff: 10 Nov 2011, scored once at the end. Six monthly
backtest cutoffs run from May to September 2011.

*Note added 13 Dec 2026, after an external review: no setting was ever chosen on the test month, but the experiment
was re-run after the bugs in docs/ERROR_ANALYSIS.md section 6 were fixed, and the search test queries were scored
before and after the normaliser fix. The backtest reuses hyper-parameters tuned on 29 Sep 2011, so it is a
retrospective check, not a forward-in-time result. The text above is left as originally written.*

## 3. Cost framing (assumptions are parameters, not facts)

| Error | What it costs | Assumption used for reasoning |
|---|---|---|
| Carousel slot shows a product the customer will not buy | One wasted impression slot. Cheap individually, but the carousel is the main discovery surface | Value of a carousel conversion V. The relative lift matters, not V itself |
| Carousel misses a product the customer was about to buy | Lost discovery sale (they may still find it via search) | Same V |
| Search returns nothing for an in-catalog query | The session is usually lost. This is the most expensive search error | Treated as a hard guardrail, not traded off |
| Search returns the right family but the wrong model (e.g. red alarm clock for "粉紅色鬧鐘") | One extra click or a wrong order (returns cost) | Counted separately as the family-confusion rate |

## 4. Ship criteria (decided before results)

### Carousel: ship the two-stage ranker only if all of these hold

| # | Criterion |
|---|---|
| R1 (primary) | Test Recall@20 of the two-stage model beats the popularity list: paired bootstrap 95 % CI of the difference is above 0 |
| R2 | It beats the best single retriever on test (ALS, EASE or item-kNN) outside the CI. Otherwise ship that simpler retriever instead (baseline-ladder rule) |
| R3 (guardrail) | Catalog coverage of the recommended lists >= 10 % of the products available at the cutoff |
| R4 (latency) | `/recommend` p95 <= 150 ms at 5 concurrent users, one uvicorn worker, on this laptop (Intel i3-1115G4, 2 cores) |

### Search: ship the hybrid (BM25 + multilingual-e5) only if all of these hold

| # | Criterion |
|---|---|
| S1 (primary) | Test nDCG@10 beats BM25: paired bootstrap 95 % CI of the difference above 0 |
| S2 | No language (zh, en, mixed) where hybrid's nDCG@10 is below BM25's by more than 0.02 |
| S3 (guardrail) | Zero-result rate on in-catalog test queries <= 2 % |
| S4 (latency) | `/search` p95 <= 250 ms under the same load test |

Tuning (fusion weight, dense similarity floor, ALS/EASE/kNN hyper-parameters, number of trees) uses only the validation
cutoff and the dev third of the queries.

## 5. From offline to online

Offline lift is not conversion lift. If the offline criteria pass, the next step would be a 50/50 A/B test with
these settings:

- Primary metric: carousel conversion, the share of sessions that buy at least one recommended product.
- Assumed baseline: 3 %. This is an assumption, because the dataset has no sessions or impressions.
- Minimum detectable effect: +5 % relative.
- α = 0.05 two-sided, power 0.8.
- Four equally spaced looks with O'Brien-Fleming boundaries.
- Guardrails: search zero-result rate, catalog coverage and p95 latency.

`shoprec/abtest.py` sizes this design and simulates it. It does not run an experiment.

## 6. Out of scope

- Real Taiwanese listings and real query logs. Neither is available under a clear licence. The zh-TW titles are
  generated (see DATASET_CARD.md).
- A two-tower or other deep retriever. It was dropped from scope: ALS + LambdaRank on CPU is the honest scope for
  this data size.
- Personalised search, and buy-again recommendations.
