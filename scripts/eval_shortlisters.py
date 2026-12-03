import json
import time
from pathlib import Path
from src.shortlisters.tfidf import TfidfShortlister
from src.shortlisters.bm25 import Bm25Shortlister


def main() -> None:
    t0 = time.time()
    tools = json.loads(Path("configs/tools_catalog.json").read_text(encoding="utf-8"))
    gold_rows = json.loads(Path("results/gold_tools.json").read_text(encoding="utf-8"))
    eval_rows = [r for r in gold_rows if r.get("query") and r.get("gold_tools")]
    print(f"Loaded {len(tools)} tools and {len(eval_rows)} tasks in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    tfidf = TfidfShortlister().fit(tools)
    print(f"Fitted TF-IDF in {time.time() - t1:.1f}s", flush=True)

    for k in [10, 20, 50]:
        hits = 0
        for idx, row in enumerate(eval_rows, 1):
            preds = set(tfidf.rank(row["query"], top_k=k))
            if set(row["gold_tools"]).issubset(preds):
                hits += 1
            if idx % 500 == 0 or idx == len(eval_rows):
                print(f"  TF-IDF @{k}: {idx}/{len(eval_rows)} ({hits} hits)", flush=True)
        print(f"TF-IDF | all-gold@{k:2d}: {hits / len(eval_rows) * 100:.2f}% ({hits}/{len(eval_rows)})", flush=True)

    t2 = time.time()
    bm25 = Bm25Shortlister().fit(tools)
    print(f"Fitted BM25 in {time.time() - t2:.1f}s", flush=True)

    for k in [10, 20, 50]:
        hits = 0
        for idx, row in enumerate(eval_rows, 1):
            preds = set(bm25.rank(row["query"], top_k=k))
            if set(row["gold_tools"]).issubset(preds):
                hits += 1
            if idx % 250 == 0 or idx == len(eval_rows):
                print(f"  BM25   @{k}: {idx}/{len(eval_rows)} ({hits} hits)", flush=True)
        print(f"BM25   | all-gold@{k:2d}: {hits / len(eval_rows) * 100:.2f}% ({hits}/{len(eval_rows)})", flush=True)


if __name__ == "__main__":
    main()
