# TF-IDF n-gram experiment comparison

## Scope and protocol

These four additional TF-IDF configurations compare unigram+bigrams and
unigram+bigrams+trigrams against the existing unigram baseline. All reported
runs use the 331-query development split, seed 42, the MCP-verified inventory,
and Top-K cutoffs 1, 5, 10, 20, and 50.

The values below are the results previously obtained in the project experiment
session and transcribed into the comparison CSV. The raw per-query prediction
artifacts from that session were not available to verify in this repository
update. Treat these rows as **reported historical results**, not as a claim
that the experiment was rerun during this repository update. Use the command
below to regenerate fresh raw artifacts in the current checkout.

## Results

All-gold@K is the fraction of queries for which every gold tool appears in the
top K. MRR@20 is mean reciprocal rank of the first relevant result within the
top 20.

| Schema | TF-IDF n-gram range | All-gold@1 | @5 | @10 | @20 | @50 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic | (1, 1), original | 24.77% | 51.96% | 64.35% | 75.83% | 92.75% | 0.4175 |
| Basic | (1, 2) | 24.77% | 49.85% | 62.54% | **77.64%** | 92.45% | 0.4126 |
| Basic | (1, 3) | **25.08%** | 49.85% | 62.24% | **77.64%** | **92.75%** | 0.4153 |
| Expanded | (1, 1), original | 23.26% | 45.92% | 60.42% | 74.02% | 91.84% | 0.3868 |
| Expanded | (1, 2) | **24.17%** | **46.83%** | 57.40% | 74.02% | 91.84% | 0.3969 |
| Expanded | (1, 3) | **24.17%** | 46.53% | **58.61%** | **74.92%** | 91.54% | **0.3991** |

## Interpretation

- On the Basic representation, both n-gram configurations improve All-gold@20
  from 75.83% to 77.64% (+1.81 percentage points; 6 additional queries).
- The original Basic unigram model remains stronger at @5, @10, and MRR@20.
- Expanded trigram gives a smaller @20 improvement over Expanded unigram:
  74.92% vs 74.02% (+0.90 percentage points; 3 additional queries).
- N-grams do not improve every cutoff consistently. The result depends on
  schema representation and the chosen ranking metric.

The historical Basic timing observations were approximately 0.340 s fit /
0.708 ms mean query latency for (1,2), and 1.310 s / 0.738 ms for (1,3).
Timing is environment-dependent. Expanded timing values were not retained.

## Reproduction

From the repository root:

```bash
bash scripts/run_tfidf_ngram_experiments.sh
```

Or run one configuration manually:

```bash
python -m scripts.run_experiment --method tfidf --split dev \
  --schema-mode basic --tfidf-ngram-min 1 --tfidf-ngram-max 2 \
  --top-k 1 5 10 20 50 --seed 42 \
  --inventory configs/mcp_inventory.json --run-name tfidf_basic_ngram_1_2
```

The original default remains `ngram_range=(1, 1)`, so existing TF-IDF
baseline behavior is unchanged unless the new CLI flags are supplied.

## Relationship to BM25 and hybrid retrieval

These experiments modify only TF-IDF. They do not change BM25, BM25-split,
dense retrieval, or the existing hybrid implementation. The best reported
TF-IDF Basic All-gold@20 is 77.64%; the repository's BM25-split result remains
81.87%. The lexical n-gram findings alone do not establish that replacing the
hybrid's BM25 component would improve hybrid performance.
