# Interview story: shoprec-tw (PTARD-R-H)

Use for product-company ML roles: Appier, 91APP, Shopline, momo, PChome, Pinkoi, KKday, Dcard, LINE Taiwan, Flipkart,
Meesho, Swiggy, Zomato. It is a solo portfolio project on public data. Say so, and never call it a job or a
deployment. Every model-quality number is in README.md with its 95 % CI.

## 60-90 second version

**P (Problem).** An online shop needs two things for its Taiwanese storefront:
- A home-page carousel that shows each customer products they have not bought yet.
- A search box that works when people type Traditional or Simplified Chinese, full-width characters from a phone
  keyboard, 臺 or 台, or English design names mixed with Chinese.

For both, the question a product team asks is: is the new model good enough to replace the simple one (a best-seller
list, a keyword index)?

**T (Technology, and why).**
- **Recommendations: two-stage.** Cheap retrievers (ALS, EASE, item-kNN, popularity) narrow 4,700 products to about
  160 candidates. A LightGBM LambdaRank model then orders them with 22 point-in-time features. Why: each retriever
  alone is good at one thing, and a learned ranker combines their scores with recency and popularity signals.
  LambdaRank optimises the order of the list directly.
- **Search: hybrid.** BM25 on character n-grams (for exact codes and full-width text) plus multilingual-e5
  embeddings (for synonyms and typos), fused with a weight tuned on dev queries.
- **Normalisation is the boring part that matters.** One matching key folds full-width to half-width and Traditional
  to Simplified, so 臺/檯/台 and 熱水袋/热水袋 all hit the same index entry.

**A (Approach).**
1. Wrote the ship criteria first: one primary metric per feature, a p95 latency budget, and guardrails for
   zero-result rate and catalog coverage.
2. Evaluated forward in time only. Every model sees data before a cutoff and is scored on the next month. Tuning
   used a validation cutoff; no setting was chosen on the test month.
3. Ran a baseline ladder (popularity → item-kNN → EASE → ALS → two-stage), 5 seeds, bootstrap CIs and paired tests.
4. Ran the fixed recipe on six earlier months (a retrospective check: its hyper-parameters came from the last of
   those months), measured decay, and simulated an A/B design with a sequential stopping rule.

**R1 (Role).** Solo, end to end:
- the problem doc;
- data cleaning and the leakage audit;
- the zh-TW query set and its labelling rules;
- models, tests, API, Docker and CI.

**D (Delivery).**
- FastAPI `/recommend` and `/search`, Docker, GitHub Actions CI.
- 79 tests: data contract, point-in-time leakage, CheckList behavioural tests, training/serving parity.
- One `make reproduce` regenerates every README table, and CI fails if the README and the results disagree.

**R2 (Result).**
- **Recommendations:** Recall@20 0.125 vs 0.079 for the best-seller list, **+59 % [+46, +73]** over 1,344 customers
  in the Christmas test month. In the retrospective backtest it beat the list in all six earlier months, by +58 % to
  +109 %.
- **Search:** nDCG@10 **0.82 vs 0.73** for BM25, a difference of +0.09 [+0.05, +0.13] on 90 in-catalog test
  queries. Some test queries ask for the same products as a dev query; on the 62 that do not, the gain is smaller,
  **+0.06 [+0.03, +0.09]**. Say the smaller number if asked how robust it is. It is better in Chinese (54 test
  queries) and English (29); the mixed zh+en gain is small and rests on only 7 queries.
- **The honest part:** search failed my own latency budget. p95 was 320 ms against 250 ms under 5 concurrent users
  on a 2-core laptop, so I wrote "not yet" rather than "ship". One request alone takes about 24 ms. My hypothesis
  is queueing on a shared 2-core CPU, but I did not measure it per request, so I do not claim it.

**H (Hooks: plant 1-2, explain only when asked).**
- "forward-in-time evaluation"
- "the parity test caught a float32 bug"
- "the static best-seller list decays fast"
- "peeking inflates false positives"

## Hook answers (2 sentences each, plus one follow-up)

| Hook | Two sentences | If they push |
|---|---|---|
| Forward-in-time evaluation | "Every feature is computed from rows before the cutoff, and the labels are the next month's purchases. A test deletes all future rows and checks that no feature changes." | Why not a random split? It leaks future popularity into training. The Christmas month also behaves differently: popularity is unusually strong, and ALS and EASE alone no longer beat it. |
| Parity test caught a float32 bug | "Training scores many customers at once; the API scores one. A test compares them, and it failed because a float32 matrix product gives different last bits for a batch than for one row." | Fix: float64 plus rounding. I restarted the full experiment so no reported number came from the old code (docs/ERROR_ANALYSIS.md, section 6). |
| Static list decays | "If nobody refreshes the best-seller list, it loses 35-52 % of its recall within one to five months. A ranker frozen for five months loses only 3-7 %, because its features are still recomputed at each scoring date." | So the retraining rule is: refresh features and candidates on every run, and re-train the ranker every 4 weeks. PSI alone over-alarms, because item age drifts mechanically. |
| Peeking | "If you check an A/B test every week at z = 1.96, the false-positive rate is about 13 %, not 5 %. I simulated the design with O'Brien-Fleming boundaries and it stays at about 5 %." | Sample size: about 208k sessions per arm for +5 % relative on a 3 % assumed baseline. The 3 % is an assumption, because the data has no sessions. |
| Why hybrid search | "BM25 nails exact codes and full-width text, and embeddings catch synonyms and typos. Fused, they beat BM25 by 0.09 nDCG, or 0.06 on test queries that have no near-duplicate in the dev set." | Failure: 腳踏墊 (door mat) pulled bicycles (腳踏車) because character bigrams overlap. Not fixed (I did not tune on test queries). Planned fix: word segmentation with a product dictionary. |

## Questions to expect, with honest answers

- **"Are the Chinese titles real?"** No. They are generated by a glossary translation I built, because there is no
  Taiwanese catalog with a clear licence. The comparison between systems is fair, but absolute numbers on real
  listings would differ.
- **"Did you deploy it?"** No. It runs in Docker locally, and the A/B section is a design simulation, not a result.
- **"What would you do with real data?"** Log impressions and evaluate with IPS, use real query logs with native
  labellers, add content-based candidates for new arrivals, and run the sized A/B test.
