# Error analysis

The tables marked *generated* come from `results/*.json` (`python -m shoprec.report`). The hypotheses and the
"tried" notes are written by hand after reading those failures.

## 1. Search: the worst test queries (generated)

<!-- BEGIN:SEARCH_WORST -->
| id | Query | Lang / type | Hybrid nDCG@10 | BM25 | Hybrid top 3 (zh-TW title / English title, grade) |
|---|---|---|---|---|---|
| q010 | 午餐盒 | zh / synonym | 0.00 | 0.00 | 午餐袋森林 / LUNCH BAG WOODLAND (grade 0); 午餐袋 SUKI 設計 / LUNCH BAG SUKI  DESIGN (grade 0); 午餐袋 SPACEBOY 設計 / LUNCH BAG SPACEBOY DESIGN (grade 0) |
| q017 | 下午茶點心架 | zh / synonym | 0.00 | 0.00 | 下午茶鉛筆 RUBBER / TEATIME PENCIL WITH RUBBER (grade 0); 下午茶 PUSH DOWN RUBBER / TEATIME PUSH DOWN RUBBER (grade 0); 下午茶蛋糕模 HANDLE / TEATIME CAKE TIN WITH HANDLE (grade 0) |
| q047 | 撲滿 | zh / synonym | 0.00 | 0.00 | 撲克牌保持冷靜 CARRY / PLAYING CARDS KEEP CALM & CARRY ON (grade 0); 迷你撲克牌 GYMKHANA / MINI PLAYING CARDS GYMKHANA (grade 0); 撲克牌 I 愛倫敦 / PLAYING CARDS I LOVE LONDON (grade 0) |
| q053 | 掛鉤 | zh / variant | 0.00 | 0.00 | 6 鉤織 STRAWBERRIES / 6 CROCHET STRAWBERRIES (grade 0); 鉤織玫瑰 DES CLOTHES 衣架 / CROCHET ROSE DES CLOTHES HANGER (grade 0); 鉤織 POODLE 鑰匙圈 / CROCHET POODLE KEYRING (grade 0) |
| q109 | pillow case | en / synonym | 0.00 | 0.00 | PATCHWORK 鉛筆盒蝴蝶 / PATCHWORK PENCIL CASE BUTTERFLY (grade 0); DENIM PATCH 鉛筆盒蝴蝶 / DENIM PATCH PENCIL CASE BUTTERFLY (grade 0); 鉛筆盒生活 BEAUTIFUL / PENCIL CASE LIFE IS BEAUTIFUL (grade 0) |
| q104 | afternoon tea stand | en / synonym | 0.22 | 0.22 | 茶時光蛋糕架禮物盒 / TEA TIME CAKE STAND IN GIFT BOX (grade 2); NEWSPAPER 架 / NEWSPAPER STAND (grade 0); 茶時光紙燈籠 / TEA TIME PAPER LANTERNS (grade 0) |
| q013 | 腳踏墊 | zh / synonym | 0.30 | 0.00 | 腳踏車 PUNCTURE REPAIR 組 / BICYCLE PUNCTURE REPAIR KIT (grade 0); 壁飾腳踏車 SAFETY / WALL ART BICYCLE SAFETY (grade 0); 經典 CHROME 腳踏車鈴鐺 / CLASSIC CHROME BICYCLE BELL (grade 0) |
| q125 | band aids tin | en / synonym | 0.30 | 0.00 | 雛菊 HAIR BAND / DAISY HAIR BAND (grade 0); 蝴蝶 HAIR BAND / BUTTERFLY HAIR BAND (grade 0); PHARMACIE FIRST AID 鐵盒 / PHARMACIE FIRST AID TIN (grade 0) |
| q023 | 復古圓點檯燈 | zh / exact | 0.46 | 0.46 | 復古圓點檯燈 / RETROSPOT LAMP (grade 2); COOKING 組復古圓點 / COOKING SET RETROSPOT (grade 0); 紅色復古圓點碗 / RED RETROSPOT BOWL (grade 0) |
| q050 | 聖誕紙巾 | zh / exact | 0.46 | 0.46 | 復古聖誕紙巾 20入組 / SET OF 20 VINTAGE CHRISTMAS NAPKINS (grade 2); 復古聖誕紙禮物袋 / VINTAGE CHRISTMAS PAPER GIFT BAG (grade 0); 50'S 聖誕紙禮物袋 / 50'S CHRISTMAS PAPER GIFT BAG (grade 0) |
| q074 | 餐巾纸 草莓 | zh / simplified | 0.46 | 0.46 | 草莓紙巾 20入組 / SET/20 STRAWBERRY PAPER NAPKINS (grade 2); 草莓野餐袋 / STRAWBERRY   PICNIC BAG (grade 0); 草莓便當盒餐具 / STRAWBERRY LUNCH BOX WITH CUTLERY (grade 0) |
| q088 | jumbo bag 貓頭鷹 | mixed / mixed | 0.46 | 0.29 | 超大購物袋貓頭鷹 / JUMBO BAG OWLS (grade 2); 貓頭鷹 CHARLOTTE 袋 / OWLS CHARLOTTE BAG (grade 0); SPACE 貓頭鷹 / SPACE OWL (grade 0) |
<!-- END:SEARCH_WORST -->

## 2. "Right product family, wrong model" (generated)

Queries where the hybrid's top result is in the right family but is the wrong model or variant (grade 1):

<!-- BEGIN:FAMILY_CONFUSION -->
| id | Query | Hybrid top 1 (right family, wrong model) | Labelled products |
|---|---|---|---|
| q086 | retrospot 便當盒 | SPACEBOY LUNCH BOX | 1 exact / 8 family |
<!-- END:FAMILY_CONFUSION -->

## 3. Out-of-catalog queries (generated)

<!-- BEGIN:NULL_QUERIES -->
| Out-of-catalog query | BM25 top 1 | Hybrid top 1 |
|---|---|---|
| 充電寶 | empty | HEART BUTTONS JEWELLERY BOX |
| 藍牙耳機 | empty | BLUE SHARK HELICOPTER |
| 電競椅 | empty | SCHOOL DESK AND CHAIR |
| noise cancelling headphones | empty | CAMOUFLAGE EAR MUFF HEADPHONES |
| 掃地機器人 | ROBOT PENCIL SHARPNER | ROBOT PENCIL SHARPNER |
<!-- END:NULL_QUERIES -->

## 4. Hypotheses and what was tried (hand-written)

Read together, the generated tables above show five failure patterns. Each has a hypothesis and what was or was not
tried. Nothing was changed in response to a **test** query. The fixes in section 6 were triggered by unit or
behavioural tests, and they are disclosed there.

| # | Pattern (real examples) | Hypothesis | Tried / next step |
|---|---|---|---|
| 1 | **Character overlap with the wrong family.** 腳踏墊 (door mat) → bicycle products. 撲滿 (piggy bank) → playing cards. 午餐盒 (lunch box) → lunch **bags** | BM25 runs on character uni/bi-grams: 腳踏墊 shares 腳踏 with 腳踏車 (bicycle), 撲滿 shares 撲 with 撲克牌, 午餐盒 shares 午餐 with 午餐袋. multilingual-e5-small does not know 撲滿 = 存錢筒 or 腳踏墊 = 門墊 well enough to outvote the lexical side | Not fixed, to avoid tuning on test queries. Next: word segmentation with a product dictionary (jieba plus glossary terms), so 腳踏車 is one token, and synonym pairs mined from query reformulations in a real log |
| 2 | **Variant character not folded.** 掛鉤 (hook) → crochet items | 鉤/勾 are both used for "hook", but OpenCC folds them to different Simplified characters (钩 / 勾). Under minimum-should-match the lexical side then matches nothing useful, and the dense model links 鉤 to 鉤織 (crochet) | Deliberately **not** added to the variant table after seeing this test query. With a fresh query set, a reviewed variant list (鉤/勾, 台/臺/檯, 裡/裏) would be added and validated on dev |
| 3 | **English synonyms with a misleading head noun.** "pillow case" → pencil cases. "band aids tin" → hair bands. "afternoon tea stand" → newspaper stand | BM25 matches the head noun ("case", "band", "stand"). e5-small embeds the short query close to products sharing that word | Hybrid weight alpha = 0.6 (tuned on dev) still lets BM25 dominate these. A cross-encoder re-ranker over the top 50 is the standard next step. It was not added, because the CPU latency budget is already the binding constraint (see S4) |
| 4 | **Right product first, family not next.** "jumbo bag red retrospot" → the right bag, then a Charlotte bag and a lunch bag before other jumbo bags. 聖誕紙巾 → the right napkins, then Christmas gift bags | Graded nDCG rewards showing the rest of the family (other jumbo bags) next. Both systems rank "red retrospot" or "Christmas" attribute matches above same-family products | This is a ranking-objective question: a product team may prefer variety. Family grouping (collapse by family, show variants) would be a UI decision, not a model fix |
| 5 | **Out-of-catalog queries return products.** All 5 test ones (充電寶, 藍牙耳機, 電競椅, 掃地機器人, "noise cancelling headphones") return something | The best e5-small cosine is 0.81-0.94 (median 0.89) for in-catalog queries and 0.80-0.87 (median 0.85) for out-of-catalog ones, so the ranges overlap. On dev, raising the dense floor costs nDCG at every step: 0.895 at tau 0.76, 0.884 at 0.82, 0.845 at 0.84, where 4 % of in-catalog dev queries also go empty. Tuning therefore picked the bottom of the grid (0.76). BM25 alone is correctly empty for 4 of the 5, thanks to minimum-should-match | Honest gap. A production fix is a calibrated "no good match" classifier on (max cosine, BM25 coverage, query language) trained on logged zero-click queries, or a larger encoder with better-separated scores (Colab notebook) |

**Where the hybrid clearly helps** (from the by-type table):
- Typos: 熱水代 for 熱水袋, "hot water botle".
- Synonyms: 暖水袋, 夜燈.
- Attribute queries, where BM25 finds the family and the dense model breaks ties on colour or design.

**Where it does not:** the 3 臺/台 "variant" queries. The hybrid is on par with BM25 there, and below the dense model alone,
because of 掛鉤 (pattern 2). The no-normalisation ablation shows the normaliser matters for full-width queries
(−0.30 nDCG on that type without it), but the overall effect is not significant (4 full-width test queries).

## 5. Recommendation slices (generated)

<!-- BEGIN:REC_SLICES -->
| Customer slice (orders before cutoff) | n | Popularity | EASE | ALS | Two-stage |
|---|---|---|---|---|---|
| light (1-2 orders) | 335 | 0.077 [0.063, 0.091] | 0.100 [0.084, 0.117] | 0.101 [0.083, 0.118] | 0.122 [0.105, 0.140] |
| medium (3-9 orders) | 519 | 0.075 [0.065, 0.086] | 0.084 [0.071, 0.098] | 0.077 [0.065, 0.090] | 0.122 [0.107, 0.138] |
| heavy (10+ orders) | 490 | 0.085 [0.071, 0.100] | 0.058 [0.046, 0.070] | 0.054 [0.043, 0.065] | 0.132 [0.116, 0.148] |

- **New-arrival products** (first sold < 30 days before the cutoff): 1,861 label pairs (7.0 % of all). Share put in the top 20: popularity 7.6 %, item_knn 0.1 %, ease 0.1 %, als 0.1 %, two_stage 17.8 %.
- **Cold-start customers** (no history, n = 152): served the popularity list; Recall@20 0.066 [0.048, 0.087].
<!-- END:REC_SLICES -->

What the slices say (hand-written; numbers from the generated table above and `results/recsys.json`):

1. **Heavy customers are where ALS and EASE fail.** On customers with 10+ orders they score 0.054-0.058, below plain
   popularity (0.085). The two-stage ranker recovers (0.132) because it can mix in popularity and recency.
   *Hypothesis, not verified:* heavy customers have broad histories, so the collaborative scores spread over many
   products, and the task excludes everything they already bought. A check would be to plot CF recall against
   history length in finer bins.
2. **New arrivals.** 7 % of next-month purchases are products first sold less than 30 days before the cutoff. ALS,
   EASE and item-kNN almost never recommend them (0.1 %), because new products have too few interactions. The
   two-stage model puts 17.8 % of them in the top 20. `i_age_days` has the largest gain share in the ranker, but
   removing the whole item-metadata group costs only −0.002 Recall@20 (not significant), so the popularity and
   trend features carry the same signal. I do not claim one feature "rescues" new arrivals.
3. **Cold-start customers** (152, no history) get the popularity list: Recall@20 0.066. Nothing smarter is tried.
4. **Seasonality.** The test month (10 Nov to 9 Dec 2011) is the Christmas peak. There, ALS (0.0745) and EASE
   (0.0785) do not beat popularity (0.0788), although they did in some backtest months. The two-stage lift over
   popularity ranges from +58 % to +109 % across the six backtest months, so one month's number should not be
   quoted alone. The backtest uses hyper-parameters tuned on the last backtest month (29 Sep), so it is a
   retrospective check of one recipe, and its lifts are, if anything, optimistic for the earlier months.
5. **The ceiling is retrieval, not ranking.** The 160 candidates per customer contain only 31 % of the products
   bought next month, and 1.7 % of label pairs are products launched after the cutoff, which no model can
   recommend. A better ranker cannot pass 0.31.

Limitations of the tuning (honest list):
- The chosen ALS parameters (32 factors, reg 0.1, alpha 2) all sit on the edge of the grid. A wider grid might do
  better; it was not run because of CPU time.
- The number of trees comes from early stopping on the validation cutoff, with a floor of 50. The run logged 50,
  so early stopping stopped at or before 50 trees (the log records the value after the floor; the code now logs
  both). The ranker is small, and a stronger ranker is not the main bottleneck (see point 5).

## 6. Bugs that tests caught during the build (kept here on purpose)

| Found by | Problem | Fix | Effect on reported numbers |
|---|---|---|---|
| `test_batch_and_single_user_features_are_identical` (training/serving parity) | ALS scores were computed with a float32 matrix product. A batch of customers (training) and a single customer (API) got different last bits, and near-ties could reorder. | Scores computed in float64 and rounded to 9 decimals | The full recommender experiment was restarted with the fix. No reported number comes from the old code |
| `test_glossary_has_no_conflicts_and_is_traditional` | The first normaliser folded everything to Traditional with OpenCC `s2t`, which rewrites correct Traditional text (托盤 → 託盤, 後背包 → 後揹包). Simplified queries for those products could not match | Matching key now folds to Simplified (`t2s`, almost many-to-one). The dense model sees Taiwan Traditional via `s2twp` | First test-set run (archived in `results/archive/search_v1_s2t_normalisation.json`): hybrid nDCG@10 0.820 [0.758, 0.874] vs BM25 0.732. Current: see README |
| `test_invariance_hybrid[檯燈-台燈]` | The dense model saw 檯燈 and 台燈 as different strings | Dense query text pivots through Simplified before `s2twp`, so every script variant gives the same text | Included in the current numbers |
| `test_minimum_functionality_bm25[門墊 英國國旗]` | The glossary translated UNION JACK but not UNION FLAG, so "DOORMAT UNION FLAG" became 門墊 UNION 旗子 | Glossary entry added (a data fix, not a model change). The MFT's own expectation was also wrong: the catalog has only two Union-flag doormats, so "top 3 all doormats" was impossible, and it now checks the top 2 | Disclosed: this fix touches titles that test queries 英國國旗地墊 and union jack 抱枕套 retrieve |
| The Docker build's own gate (`python -m shoprec.train --check`) | Inside the Linux image the refitted model's top-20 lists overlapped the experiment's only 85.6 % (100 % on the Windows machine that ran the experiment). A stage-by-stage dump on both platforms showed EASE, item-kNN, popularity and all non-ALS features bit-identical; only implicit's float32 ALS factors differed (5th-6th significant digit). That changed the ALS candidates of about 1 % of customers, so the ranker trained on 12 different rows out of 467k and LightGBM grew different trees | The gate now checks quality, not identity: the refit's Recall@20 on the full test month must lie inside the reported 95 % CI. The overlap is still printed. Same-platform training/serving parity stays covered by the pytest parity tests | None on the reported numbers (all from one machine). The model served from Docker is an equivalent refit, not the identical model: its test-month Recall@20 is 0.1227, inside the reported CI but slightly below the 5-seed range (0.124-0.127) |
| Docker smoke test (manual calls to `/search` and `/recommend`) | Two service codes pass the product-code pattern (NEXT DAY CARRIAGE, PACKING CHARGE: 93 lines, 0.01 %), and one title translates "PACK OF SIX" as a stray 入 | Not fixed: documented in docs/DATASET_CARD.md, with the fix (a description deny-list; word numbers in the quantity pattern) listed for a next version | None yet; fixing them requires a full re-run |
