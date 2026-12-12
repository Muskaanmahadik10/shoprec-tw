# Résumé bullets (shoprec-tw, portfolio project)

Personal portfolio project on public UCI data (Online Retail II, CC BY 4.0). Not employment or client work, and not
deployed. The Traditional Chinese titles are machine-generated from a glossary I built, not a real Taiwanese catalog.
Numbers are from `results/*.json`; regenerate with `make reproduce`. Use 3-4 of these under "Projects", not
"Experience".

- **shoprec-tw: e-commerce recommendation and bilingual search (Python, implicit ALS, LightGBM LambdaRank,
  multilingual-e5, FastAPI, Docker).** Built a two-stage recommender (ALS / EASE / item-kNN / popularity candidates,
  then a LambdaRank ranker on 22 point-in-time features), evaluated forward in time only, with a leakage test that
  deletes all future rows and checks that no feature changes.
- **Recommendation result:** Recall@20 0.125 vs 0.079 for a best-seller list on the held-out Christmas month (1,344
  customers, 5 seeds): +59 % relative, 95 % CI +46 to +73 %. In a retrospective backtest of the same recipe it was
  ahead in all six earlier months (+58 % to +109 %). A decay study showed a frozen best-seller list loses 35-52 % of
  its recall within five months, which set the retraining rule.
- **zh-TW + English hybrid search:** wrote 143 queries (48 for tuning, 95 for testing; 臺/台, full-width model
  numbers, Traditional/Simplified, typos and synonyms, mixed zh+en, plus out-of-catalog queries) with rule-based
  graded labels over glossary-translated titles. BM25 + embedding fusion reached nDCG@10 0.82 vs 0.73 for BM25 on 90
  in-catalog test queries (+0.09, CI +0.05 to +0.13); +0.06 (CI +0.03 to +0.09) on the 62 that do not share their
  products with a tuning query. Misses ("right family, wrong model") are analysed in an error-analysis doc, and an
  unfixed one is kept as a strict expected-failure test.
- **Rigour and MLOps:** ship criteria written before the experiment; bootstrap CIs and paired tests; ablations; an
  A/B design simulation (power analysis, O'Brien-Fleming stopping, peeking false-positive rate 13 % vs 5 %);
  training/serving parity test; Locust load test (reported honestly: search p95 320 ms missed my 250 ms budget);
  79 pytest tests, Docker and GitHub Actions CI, and README tables generated from results and checked in CI.
