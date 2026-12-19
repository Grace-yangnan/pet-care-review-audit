# -*- coding: utf-8 -*-
"""Prompted extraction of the eight review dimensions with DeepSeek (OpenAI-compatible API).

Reads settings from .env in the project root:
    DEEPSEEK_API_KEY=...
    DEEPSEEK_BASE_URL=https://api.deepseek.com
    DEEPSEEK_MODEL=deepseek-chat

Usage:
    python scripts/extract_llm.py --limit 50     # pilot
    python scripts/extract_llm.py                # full corpus, resumable
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:  # optional: only the original extractor needs it
    requests = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "data_pet", "reviews_clean.jsonl")
OUT = os.path.join(ROOT, "data_pet", "extracted.jsonl")


def load_env(path=os.path.join(ROOT, ".env")):
    env = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        env.setdefault(k, os.environ.get(k, ""))
    env["DEEPSEEK_BASE_URL"] = env["DEEPSEEK_BASE_URL"] or "https://api.deepseek.com"
    env["DEEPSEEK_MODEL"] = env["DEEPSEEK_MODEL"] or "deepseek-chat"
    return env


SYSTEM = """You are an annotator of pet-care app reviews. Extract only what the review states.
Return JSON with keys: dims (object), evidence (object), abstain (boolean).
dims must contain only dimensions that are present, each mapped to a severity in [0,1]:
D1 reliability and stability: crashes, freezes, login loops, failed sync.
D2 health and veterinary information: wrong dosage, unsafe feeding or symptom advice,
misread records, missing escalation.
D3 service fulfilment: a booked service (grooming, sitting, walking, transport, delivery)
was not performed, late, cancelled or performed badly. Poor customer support alone is D8, not D3.
D4 commerce and payment: double charges, failed refunds, subscription traps, misstated price.
D5 device connectivity: feeder, fountain, camera, tracker or litter box pairing, offline,
battery or firmware failure.
D6 data, privacy and account: lost pet records, account deletion, unexpected permissions,
data sharing, breach.
D7 community governance: scams, illegal breeding or animal trade, harassment between users,
harmful misinformation left unmoderated. An insult aimed at the company alone is not D7.
D8 usability, cost and value: ads, paywall, price, clutter, forced registration, disliked
redesign, and unresponsive or abusive customer support.
Severity anchors: 0.2 preference or cosmetic; 0.4 functional failure with a workaround;
0.6 functional failure without a workaround; 0.8 financial loss, data loss or a missed care
obligation; 1.0 welfare or safety event.
evidence maps each present dimension to a verbatim span copied from the review (no paraphrase).
abstain is true only when the review contains no evaluable content. Do not infer.
Use the review's own language. Output JSON only."""


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no json object")
    return json.loads(text[start:end + 1])


def call(env, review, session):
    user = f"App: {review.get('app_name','')} | rating: {review.get('rating')} | text:\n" \
           f"{review.get('title','')}\n{review.get('text','')}"
    payload = {
        "model": env["DEEPSEEK_MODEL"],
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": 400,
        "response_format": {"type": "json_object"},
    }
    url = env["DEEPSEEK_BASE_URL"].rstrip("/") + "/chat/completions"
    for attempt in range(4):
        try:
            r = session.post(url, json=payload, timeout=60,
                             headers={"Authorization": "Bearer " + env["DEEPSEEK_API_KEY"]})
            if r.status_code == 429:
                time.sleep(5 + attempt * 5)
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            rec = parse_json(content)
            dims = {k: float(v) for k, v in rec.get("dims", {}).items()
                    if k in DIM_CODES and 0 <= float(v) <= 1}
            rec["dims"] = dims
            return rec
        except Exception as e:
            if attempt == 3:
                return {"error": str(e)[:200]}
            time.sleep(2 + attempt * 3)


DIM_CODES = {f"D{i}" for i in range(1, 9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    env = load_env()
    if not env["DEEPSEEK_API_KEY"]:
        sys.exit("缺少 DEEPSEEK_API_KEY：请在项目根目录的 .env 中配置后重试。")

    reviews = [json.loads(l) for l in open(IN, encoding="utf-8")]
    if args.limit:
        by_seg = {}
        for r in reviews:
            by_seg.setdefault(r["segment"], []).append(r)
        per = max(1, args.limit // max(1, len(by_seg)))
        picked = []
        for rs in by_seg.values():
            picked += rs[:per]
        reviews = picked[:args.limit]
        print("试抽分段:", {k: len(v[:per]) for k, v in by_seg.items()})

    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                done.add(json.loads(line)["review_id"])
            except Exception:
                pass
    todo = [r for r in reviews if r["review_id"] not in done]
    print(f"待抽取 {len(todo)} / 总 {len(reviews)}")

    lock = threading.Lock()
    session = requests.Session()
    t0 = time.time()
    with open(OUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(call, env, r, session): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            res = fut.result()
            rec = {"review_id": r["review_id"], "app_id": r["app_id"],
                   "segment": r["segment"], "storefront": r["storefront"],
                   "rating": r["rating"], "version": r["version"],
                   "group": r["group"], "date": r["date"], **res}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    print("完成，输出", OUT)


if __name__ == "__main__":
    main()
