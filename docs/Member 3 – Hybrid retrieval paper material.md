# Member 3 – Hybrid retrieval: paper material

Dec 13, 2026 · @Maram

## 1. Role and scope of Member 3

Member 3 built and evaluated the hybrid shortlister, which fuses the lexical ranking of BM25-split (Member 1) with the dense ranking of Member 2's fine-tuned embedding model, and tested whether fusion beats either retriever alone.

**Where it sits in the pipeline.** Given a natural-language query, a capability (2 or 3) and a domain, the system ranks only the tools in that capability-domain inventory and returns the top 20 tool names. Planning, argument generation, tool execution and the final answer are downstream stages and are not part of this phase.

**What Member 3 owns.**

- A configurable `HybridShortlister` that follows the shared `fit(tools)` / `rank(query, top_k)` contract.
- Two fusion families: weighted Reciprocal Rank Fusion (RRF) and weighted score fusion (min-max or z-score normalisation).
- A fast fusion sweep (`scripts/hybrid_sweep.py`) that scores every dev query once and tries 32 fusion settings on cached score vectors.
- A paired comparison tool (`scripts/member3_compare.py`) that counts the tasks the hybrid fixes and breaks relative to another run.
- Unit tests (`tests/test_hybrid.py`) and the official-format runs (`metrics.json`, `predictions.jsonl`, `errors.jsonl`) for each variant.

**What Member 3 reuses, not rebuilds.** BM25-split from Member 1 and the embedding shortlister and fine-tuned checkpoint (`bge_small_ft_s1`) from Member 2. Neither file was edited.

## 2. Methodology

The hybrid ranks one capability-domain inventory by combining two independent rankings of the same tools, so it never returns a tool outside the inventory.

### 2.1 Inputs

- **Lexical retriever (Member 1): BM25-split.** Okapi BM25 over tool text with identifier splitting, so names such as `get_count_books` match query words. Parameters k1 = 1.5 and b = 0.75.
- **Dense retriever (Member 2): fine-tuned BGE-small.** `BAAI/bge-small-en-v1.5` fine-tuned on the train split only (1,800 query-tool pairs, 2 epochs, batch size 32, learning rate 2e-5, warm-up ratio 0.1, hard negatives, seed 1). Tool text mode `full`, no query prefix, cosine similarity on normalised 384-dimensional vectors.
- **Inventory.** The MCP-verified tool list of each capability-domain pair (54 pairs in dev). Both retrievers are fitted on exactly that list.

### 2.2 Pipeline

1. Fit BM25-split and the dense model on the tools of the pair; deduplicate tool names, keeping inventory order.
2. For each query, compute one BM25 score and one cosine score for every tool of the pair.
3. Fuse the two score vectors (below) into one score per tool.
4. Sort by fused score, break ties by inventory order, and return the top K tool names (K = 20 by default).

### 2.3 Fusion methods

**Weighted Reciprocal Rank Fusion** (Cormack et al., 2009). Each retriever contributes by rank only, which makes it independent of score scales. With rank\_i(t) the 1-based rank of tool t in retriever i over the whole inventory:

```latex
S_{RRF}(t) = \sum_{i \in \{BM25, dense\}} \frac{w_i}{k + \mathrm{rank}_i(t)}
```

Parameters: the smoothing constant k (tried: 10, 30, 60, 100) and the weights w\_BM25, w\_dense (tried: dense weight 1.0 to 5.0 with BM25 weight 1.0).

**Weighted score fusion.** Each score vector is normalised per query over the inventory, then combined:

```latex
S_{score}(t) = w_{BM25} \cdot \mathrm{norm}(s_{BM25}(t)) + w_{dense} \cdot \mathrm{norm}(s_{dense}(t))
```

with min-max normalisation (s - min) / (max - min) or z-score normalisation (s - mean) / std. If all scores of a query are equal, the normalised vector is zero, so the other retriever decides. Tried dense weights 0.5 to 0.9 with BM25 weight 1 minus the dense weight.

Setting the BM25 weight to 0 turns the hybrid into the dense retriever, and setting the dense weight to 0 turns it into BM25-split. A unit test and a run on the dev split confirm that the second case reproduces Member 1's numbers exactly (81.87% All-Gold@20).

### 2.4 Implementation and contract

`HybridShortlister` implements the shared interface `fit(tools)` and `rank(query, top_k)`. It returns an ordered list of unique tool names from the supplied inventory with at most top\_k entries. It passes the contract checker on all 54 dev pairs and the repository's 36 unit tests (26 from the rest of the team plus 10 added by Member 3). All configuration values, including the model, text mode, fusion type and weights, are written to each run's `metrics.json`.

### 2.5 Evaluation protocol

- **Data.** The 331-task dev split (seed 42) with audited gold tool labels; the internal test split is not used for any decision.
- **Primary metric.** All-Gold@K: a task counts only if every gold tool is in the first K results (K = 10, 20, 50).
- **Other metrics.** Precision@K, Recall@K, MRR@K, fit time, and mean, median and P95 query latency.
- **Paired comparison.** For two runs on the same tasks, count the tasks the first run gets right and the second wrong (fixes), and the reverse (breaks). A difference of one or two tasks is treated as noise.
- **Procedure.** (1) Score every dev query once and sweep 32 fusion settings. (2) Run chosen settings through the official evaluator, one change at a time. (3) Freeze one configuration. (4) Member 1 evaluates it once on the internal test split.

## 3. Experimental setup

All Member 3 results come from the 331-task dev split with MCP-verified inventories; no decision used the internal test split.

| Item | Value |
| --- | --- |
| Source tasks | 2,206 (1,860 Capability 2; 346 Capability 3), from the IBM VAKRA benchmark |
| Splits (seed 42) | Train 1,544; dev 331; internal test 331 |
| Dev composition | 279 Capability 2 tasks, 52 Capability 3 tasks, 54 capability-domain pairs |
| Tool catalogue | 9,891 records, 9,743 unique tool names; inventories verified through the MCP server (`session.list_tools()`) |
| Gold labels | Audited exact matches plus 3 verified aliases; in dev, 279 tasks have 1 gold tool, 51 have 2 and 1 has 3 |
| Retrieval scope | One model per capability-domain pair, fitted only on that pair's tools |
| Lexical model | BM25-split, k1 = 1.5, b = 0.75 (Member 1) |
| Dense models | `bge_small_ft_s1` (Member 2, main); `bge_small_default` and `bge_base_full` (pretrained baselines); `bge_small_ft_s42` retrained by Member 3 with Member 2's script |
| Fusion settings | RRF (k in 10, 30, 60, 100; dense weight 1.0 to 5.0) and score fusion (min-max and z-score; dense weight 0.5 to 0.9): 32 settings plus the two single-retriever anchors |
| Hardware | Kaggle GPU notebook (confirm the exact GPU you used, e.g. T4) |
| Software | Python 3.13, sentence-transformers 6.3.0 (the version that saved Member 2's checkpoints) |
| Seed | 42 for splits and runs; checkpoint seeds 1, 2 (Member 2) and 42 (Member 3's retrain) |

### Reproducing the results

Code lives on the branch `feature/member3-hybrid`. After downloading Member 2's checkpoint (stored with Git LFS), `bash scripts/run_member3_all.sh` runs the dense-only sanity check (it must reproduce Member 2's 94.26% All-Gold@20), the fusion sweep, and four official hybrid runs. Each run saves `metrics.json` (with its full configuration), `predictions.jsonl` and `errors.jsonl` under `results/experiments/hybrid/dev/`. `python -m scripts.member3_compare` produces the comparison tables and paired counts used below.

## 4. Trials and results

Hybrid fusion clearly beats BM25-split and gives a small gain over a pretrained dense model, but with Member 2's fine-tuned model it is statistically indistinguishable from dense retrieval alone (94.56% vs 94.26% All-Gold@20, 4 tasks fixed and 3 broken). All numbers below are dev-split results (331 tasks), not official leaderboard scores.

### 4.1 Single-retriever baselines (teammates' runs)

| Method | All-Gold@10 | All-Gold@20 | All-Gold@50 | MRR@20 |
| --- | --- | --- | --- | --- |
| TF-IDF (Member 1) | 64.35% | 75.83% | 92.75% | 0.4175 |
| BM25 baseline (Member 1) | 66.47% | 77.04% | 93.35% | 0.4759 |
| BM25 tuned, k1 = 1.5, b = 1.0 (Member 1) | 67.07% | 78.25% | 92.45% | 0.4683 |
| BM25-split, k1 = 1.5, b = 0.75 (Member 1) | 70.39% | 81.87% | 93.66% | 0.4933 |
| bge-small pretrained, `bge_small_default` (Member 2) | 77.34% | 87.61% | 96.37% | 0.5826 |
| bge-base pretrained, `bge_base_full` (Member 2) | 79.76% | 87.61% | 97.58% | 0.6200 |
| bge-small fine-tuned, `bge_small_ft_s1` (Member 2) | 89.12% | 94.26% | 99.40% | 0.7360 |

BM25-split is the lexical retriever used in every hybrid. The hybrid tests of 4.2 use the three dense models at the bottom.

### 4.2 Hybrid versus dense, three dense models

Each block compares one dense model with its best hybrid on the same 331 tasks. "Official" rows come from `run_experiment`; "offline" rows fuse the teammates' saved top-50 prediction lists (RRF only, so tasks whose gold tools lie beyond rank 50 cannot be recovered).

| Dense model | System | Source | @10 | @20 | @50 | MRR@20 |
| --- | --- | --- | --- | --- | --- | --- |
| bge-small pretrained | dense only | Member 2 run | 77.34% | 87.61% | 96.37% | 0.5826 |
| bge-small pretrained | hybrid, RRF k = 10, dense weight 1.5 | offline | 81.87% | 89.12% | 98.49% | 0.6102 |
| bge-base pretrained | dense only | Member 2 run | 79.76% | 87.61% | 97.58% | 0.6200 |
| bge-base pretrained | hybrid, RRF k = 30 | offline | 79.76% | 89.73% | 98.19% | 0.6162 |
| bge-small fine-tuned, retrained by Member 3 (seed 42) | dense only | official | 86.40% | 92.45% | 99.09% | 0.7109 |
| bge-small fine-tuned, retrained by Member 3 (seed 42) | hybrid, RRF k = 10, dense weight 2.0 | official | 87.01% | 93.96% | 99.09% | 0.7019 |
| bge-small fine-tuned, retrained by Member 3 (seed 42) | hybrid, min-max score fusion, dense weight 0.9 | official | 87.01% | 93.35% | 99.40% | 0.7141 |
| bge-small fine-tuned, Member 2 (seed 1) | dense only | official (reproduces Member 2) | 89.12% | 94.26% | 99.40% | 0.7360 |
| bge-small fine-tuned, Member 2 (seed 1) | hybrid, RRF k = 10, dense weight 2.0 | official | 88.22% | 94.56% | 99.40% | 0.7179 |
| bge-small fine-tuned, Member 2 (seed 1) | hybrid, min-max score fusion, dense weight 0.9 | official | 89.12% | 93.96% | 99.40% | 0.7392 |

Gain of the RRF hybrid over its dense model at @20: +1.5 points with pretrained bge-small, +2.1 points with pretrained bge-base, +1.5 points with the retrained fine-tuned model, and +0.3 points (one task) with Member 2's fine-tuned model. The stronger the dense model, the less BM25 adds.

A hybrid with default settings (RRF k = 60, weights 1.0 and 1.2) gave exactly the dense score (92.45% @20, 306 of 331 tasks) with the retrained model, so a small k (10) was needed to gain anything.

### 4.3 Fusion sweep with Member 2's model

The sweep scores each query once and tries 32 settings on the cached scores. The ten best settings by All-Gold@20 all lie between 94.56% and 94.86%, i.e. within two tasks of each other and of dense alone (94.26%).

| Setting | @10 | @20 | @50 | MRR@20 |
| --- | --- | --- | --- | --- |
| RRF k = 100, dense weight 5.0 | 89.73% | 94.86% | 99.40% | 0.7278 |
| z-score fusion, dense weight 0.9 | 89.43% | 94.56% | 99.40% | 0.7374 |
| min-max fusion, dense weight 0.8 | 89.12% | 94.56% | 99.40% | 0.7365 |
| z-score fusion, dense weight 0.8 | 89.12% | 94.56% | 99.40% | 0.7321 |
| RRF k = 60, dense weight 3.0 | 88.82% | 94.56% | 99.40% | 0.7233 |
| RRF k = 10, dense weight 2.0 | 88.22% | 94.56% | 99.40% | 0.7179 |
| dense only | 89.12% | 94.26% | 99.40% | 0.7360 |

These settings were chosen from 32 candidates on the same dev tasks, so their gains are optimistic. Score fusion keeps MRR at or near the dense level; RRF with a high dense weight raises All-Gold@20 slightly but lowers MRR.

### 4.4 Paired comparisons at K = 20

"Fixes" are tasks the hybrid gets fully right and the other run does not; "breaks" are the reverse. The sign test is two-sided.

| Hybrid (RRF k = 10, dense weight 2.0) versus | Dense model | Fixes | Breaks | Sign test |
| --- | --- | --- | --- | --- |
| dense only | retrained fine-tuned | 6 | 1 | p about 0.13 |
| dense only | Member 2 fine-tuned | 4 | 3 | p about 1.0 |
| BM25-split | retrained fine-tuned | 43 | 3 | p below 0.001 |
| BM25-split | Member 2 fine-tuned | 44 | 2 | p below 0.001 |
| min-max fusion, dense weight 0.9 | Member 2 fine-tuned | 3 | 1 | p about 0.6 |

### 4.5 Latency

Measured on the retrained-model runs (GPU, tool vectors cached): median query latency 11.5 ms for the hybrid against 11.1 ms for dense only, and P95 13.1 to 13.3 ms against 12.6 ms. The mean (38 to 39 ms for both) is dominated by a few slow first calls while the GPU warms up and should not be reported alone. Fusion therefore adds well under 1 ms per query. Fit time (0.64 s hybrid, 0.08 s dense) is not comparable because the dense run reused cached tool vectors.

## 5. Analysis and discussion

Fusion helps in proportion to how weak the dense retriever is, and the fine-tuned model leaves almost nothing for BM25 to add.

**Finding 1: BM25 adds complementary evidence to pretrained embeddings.** With pretrained bge-small the hybrid gains 1.5 points at @20 and 4.5 points at @10 (offline fusion); with pretrained bge-base it gains 2.1 points at @20. A plausible reason is that lexical overlap with identifier-style tool names recovers tools that general-purpose embeddings rank low.

**Finding 2: fine-tuning absorbs most of that benefit.** Fine-tuning raises dense All-Gold@20 from 87.61% to 94.26%, a larger jump than any fusion setting achieves. With Member 2's checkpoint the best hybrids stay within two tasks of dense alone, and the same hybrid fixes 6 tasks and breaks 1 with a weaker retrained checkpoint but fixes 4 and breaks 3 with Member 2's. The gain shrinks as the dense model improves.

**Finding 3: the two fusion families trade off differently.** RRF with a small k and a high dense weight raises All-Gold@20 by about one task but lowers MRR@20 (0.7179 against 0.7360), which suggests that BM25's top ranks push some correct tools down. Min-max score fusion with dense weight 0.9 keeps MRR (0.7392) and All-Gold@10 (89.12%) at the dense level and loses one task at @20. If the downstream stage reads the whole shortlist, All-Gold@20 matters most; if it reads the top few, MRR matters more.

**Finding 4: fusion is cheap.** It adds well under 1 ms per query, since both retrievers already run in the shortlister.

### Error analysis (RRF k = 10, dense weight 2.0, Member 2's model, All-Gold@20)

| Slice | Hit rate | Tasks |
| --- | --- | --- |
| Capability 2 (dashboard APIs) | 96.4% | 279 |
| Capability 3 (multi-hop reasoning) | 84.6% | 52 |
| 1 gold tool | 96.4% (269) | 279 |
| 2 gold tools | 86.3% (44) | 51 |
| 3 gold tools | 0% (0) | 1 |

- The weakest capability-domain pairs (at least 5 tasks) are Capability 3 `computer_student` (60.0%, 5 tasks), Capability 2 `student_loan` (76.9%, 13), Capability 3 `soccer_2016` (81.2%, 16), Capability 2 `european_football_1` (83.3%, 6) and `image_and_language` (83.3%, 6).
- Missed gold tools are spread out: each of the five most frequently missed tools (for example `get_count_books_by_publication_date`, `get_device_count_by_brand_and_date`) is missed once.
- All-Gold@50 is 99.40% (329 of 331 tasks) while @20 is 94.56%, so almost every miss is a ranking problem inside the top 50, not a missing candidate. This is where a second-stage reranker or an LLM that chooses among the top 50 can help.
- Multi-tool tasks, which need every gold tool inside the cut-off, are harder (86.3% against 96.4%), and multi-hop Capability 3 tasks are the hardest.

How to read these findings: the observations about complementarity and ranking noise are consistent with the numbers but were not tested by ablation, so state them as interpretations.

## 6. Limitations and threats to validity

The main limit is statistical: on 331 dev tasks one task equals 0.30 points, so the hybrid's gain over the fine-tuned dense model is not distinguishable from noise.

- **Tuning on the evaluation split.** The fusion settings were chosen among 32 candidates (and 20 in the offline analysis) using the same dev tasks they are scored on, so reported gains are optimistic. The internal test split, run once by Member 1 on a frozen configuration, is the unbiased check.
- **Small samples within slices.** Capability 3 has only 52 dev tasks, and several capability-domain pairs have fewer than 10, so per-pair percentages swing by 10 points or more on a single task.
- **Checkpoint variance.** The dense model is the main source of variation: Member 2's three fine-tuned seeds score 93.96%, 94.26% and 94.56% All-Gold@20 on dev, and Member 3's retrained checkpoint scored 92.45%. Fusion gains were measured on one or two checkpoints, not averaged over many seeds.
- **Offline fusion is approximate.** Rows marked "offline" fuse saved top-50 lists with RRF only. They cannot recover tools beyond rank 50 and cannot test score fusion, so they are indicative; the official runs score the whole inventory.
- **Latency is not a deployment figure.** It was measured on a shared Kaggle GPU with cached tool vectors; the mean is distorted by first-call warm-up, and fit time excludes encoding when vectors are cached.
- **Retrieval-only metric.** All-Gold@K measures whether the shortlist contains every gold tool, not whether a downstream agent selects and calls them correctly.
- **Dev results are internal.** They are not official competition leaderboard scores, and the internal test result was not available when this section was written.
- **Narrow search space.** Only one lexical and one dense retriever family, fixed per-pair inventories, and global (not per-query) fusion weights were tried; learned or query-adaptive fusion and rerankers were not.

## 7. Suggested tables, figures and ready-to-paste paragraphs

### Tables for the team paper

| Table | Content | Source |
| --- | --- | --- |
| Main comparison | One row per team system (TF-IDF, BM25-split, dense, hybrid, reranker) with All-Gold@10/20/50 and MRR@20 | Section 4.1 and 4.2, merged with the other members' tables |
| Hybrid versus dense | Three dense models with and without fusion, with the gain at @20 | Section 4.2 |
| Fusion settings | Top settings from the sweep plus the single-retriever anchors | Section 4.3 (`results/reports/member3_hybrid_sweep_ft_s1.csv`) |
| Paired comparison | Fixes, breaks and sign test | Section 4.4 (`scripts/member3_compare.py`) |
| Error slices | By capability, by number of gold tools, weakest pairs | Section 5 (`scripts.error_analysis` output) |

### Figures worth drawing

1. **Pipeline diagram.** Query and inventory go to BM25-split and the dense model in parallel; their scores enter the fusion block; the top 20 tool names come out.
2. **Bar chart of All-Gold@20 per system.** BM25-split 81.87%, pretrained bge-small 87.61%, its hybrid 89.12%, fine-tuned 94.26%, its hybrid 94.56%. It shows at a glance that fine-tuning moves the metric far more than fusion.
3. **Gain versus dense strength.** Plot the hybrid's gain at @20 (+1.5, +2.1, +1.5, +0.3 points) against the dense model's own All-Gold@20 (87.61%, 87.61%, 92.45%, 94.26%). It supports the claim that fusion helps weak dense retrievers most.
4. **Fusion-setting heat map.** All-Gold@20 over rrf\_k and dense weight from the sweep CSV, with the dense-only score marked as a reference line.

### Methods paragraph

The hybrid shortlister combines a lexical and a dense retriever that are fitted on the same capability-domain tool inventory. The lexical retriever is BM25 with identifier splitting (k1 = 1.5, b = 0.75). The dense retriever is BGE-small-en-v1.5 fine-tuned on the training split with hard negatives. For each query, every tool receives a BM25 score and a cosine score, and the two are fused with weighted Reciprocal Rank Fusion, S(t) = sum over retrievers of w\_i / (k + rank\_i(t)), or with weighted min-max or z-score normalised score fusion. We tuned the smoothing constant k and the dense weight on the 331-task development split, froze one configuration (k = 10, BM25 weight 1.0, dense weight 2.0) \[update if the team freezes a different one\], and evaluated it once on the internal test split \[add the result\]. We report All-Gold@K, the share of tasks whose gold tools all appear in the first K results, together with MRR@20 and query latency.

### Results paragraph

On the development split, fusing BM25-split with a pretrained BGE-small raised All-Gold@20 from 87.61% to 89.12% (offline fusion of saved rankings), and the fine-tuned hybrid outperformed BM25-split alone by 12.7 points (94.56% against 81.87%; 44 tasks fixed, 2 broken). With the fine-tuned dense model, however, the hybrid reached 94.56% against 94.26% for dense retrieval alone (4 tasks fixed, 3 broken), a difference that a sign test cannot distinguish from chance. Fusion therefore helps weaker dense retrievers, and fine-tuning the dense model removes most of the benefit, while fusion itself costs under 1 ms per query.

### Limitations paragraph

Our conclusions rest on 331 development tasks, where one task equals 0.30 points, and the fusion settings were selected on those same tasks, so reported gains are optimistic. Results varied by 0.6 points across Member 2's fine-tuned seeds and by 1.8 points between the official checkpoint and our retrained one, and we did not average fusion gains over many seeds. The scores are retrieval-only dev results, not official leaderboard scores, and latency was measured on a shared GPU with cached tool vectors.

## 8. Open items and references

Five things must be filled or confirmed before this section goes into the team paper.

- [ ] **Frozen configuration.** Agree with the team on one hybrid setting (the text assumes RRF k = 10, BM25 weight 1.0, dense weight 2.0) and freeze it before the internal test run.
- [ ] **Internal test result.** Ask Member 1 to evaluate that configuration once on the internal test split, with the same checkpoint (`bge_small_ft_s1`), and add the numbers to Sections 4 and 7.
- [ ] **Official pretrained-hybrid run.** Section 4.2 uses offline fusion for the pretrained models. Paste the metrics of `member3_rrf_pretrained_default` and the `member3_hybrid_sweep_pretrained.csv` top rows if you want official numbers there.
- [ ] **Hardware and versions.** Fill in the GPU type and run `pip list | grep -i -E "sentence|torch|transformers"` in the notebook for exact library versions (Section 3).
- [ ] **Consistency with teammates.** Use the same metric names, rounding and tables as the other members, and decide whether to keep or drop the retrained `ft_s42` rows (they explain the weaker-dense case but are not the team model).

Where a sentence is an interpretation rather than a measured result (for example why BM25 helps pretrained models, or why RRF lowers MRR), the text says "plausible" or "suggests"; keep that wording.

### References to verify

These are from memory, not looked up for this draft: check titles, years and venues before citing.

- Cormack, Clarke and Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods", SIGIR 2009.
- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in Information Retrieval, 2009.
- Xiao et al., BGE embeddings ("C-Pack"), 2023; the model card of `BAAI/bge-small-en-v1.5`.
- Reimers and Gurevych, "Sentence-BERT", EMNLP 2019, for the sentence-transformers library.
- The IBM VAKRA benchmark and the SemEval-2027 Task 11 description, as cited by the team.
