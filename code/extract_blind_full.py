# -*- coding: utf-8 -*-
"""Full-corpus rating-blind re-extraction (stdlib only, resumable).

Same prompt as extract_blind.py (review text only, no app name, no star rating), applied to
all 14,592 reviews. The 400 reviews already in gold/blind_extracted.jsonl are reused, so the
sample and the full corpus are produced by one identical prompt.

Output: data_pet/extracted_blind_full.jsonl

Usage:
    python scripts/extract_blind_full.py --limit 5 --out data_pet/blind_test.jsonl
    python scripts/extract_blind_full.py --workers 8
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_llm import DIM_CODES, SYSTEM, load_env, parse_json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data_pet" / "reviews_clean.jsonl"
SAMPLE = ROOT / "gold" / "blind_extracted.jsonl"
OUT = ROOT / "data_pet" / "extracted_blind_full.jsonl"


def call(env, text):
    payload = {
        "model": env["DEEPSEEK_MODEL"],
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Review text:\n{text}"}],
        "temperature": 0,
        "max_tokens": 400,
        "response_format": {"type": "json_object"},
    }
    url = env["DEEPSEEK_BASE_URL"].rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, data=body,
                headers={"Authorization": "Bearer " + env["DEEPSEEK_API_KEY"],
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                content = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
            rec = parse_json(content)
            dims = {}
            for k, v in rec.get("dims", {}).items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if k in DIM_CODES and 0 <= fv <= 1:
                    dims[k] = fv
            rec["dims"] = dims
            return rec
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(6 + attempt * 6)
                continue
            if attempt == 3:
                return {"error": f"HTTP {e.code}: {e.reason}"}
            time.sleep(3 + attempt * 3)
        except Exception as e:
            if attempt == 3:
                return {"error": str(e)[:200]}
            time.sleep(3 + attempt * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    env = load_env()
    if not env["DEEPSEEK_API_KEY"]:
        raise SystemExit("未找到 DEEPSEEK_API_KEY，请检查 .env")

    reviews = [json.loads(l) for l in open(IN, encoding="utf-8")]
    done = set()
    for p in (SAMPLE, Path(args.out)):
        if p.exists():
            for line in open(p, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if "error" not in rec:
                    done.add(rec["review_id"])
    todo = [r for r in reviews if r["review_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"总 {len(reviews)} | 已抽 {len(done)} | 本次 {len(todo)}")

    lock = threading.Lock()
    t0 = time.time()
    errors = 0
    with open(args.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {}
        for r in todo:
            text = (r.get("title", "") + "\n" + r.get("text", "")).strip()
            futs[ex.submit(call, env, text)] = r
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            res = fut.result()
            if "error" in res:
                errors += 1
            rec = {"review_id": r["review_id"], "app_id": r["app_id"],
                   "segment": r["segment"], "storefront": r["storefront"],
                   "rating": r["rating"], "version": r["version"],
                   "group": r["group"], "date": r["date"], **res}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}  {time.time()-t0:.0f}s")
    print(f"完成 {len(todo)} 条，错误 {errors}，用时 {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
