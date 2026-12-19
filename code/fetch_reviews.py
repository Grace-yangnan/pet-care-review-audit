# -*- coding: utf-8 -*-
"""
fetch_reviews.py — 抓取 App Store 评论（官方公开 RSS，最多约 500 条/区/App）。
零依赖：只用 Python 标准库 urllib。

用法:
    python fetch_reviews.py --apps apps.csv --storefronts cn us gb jp --out data

特性:
    - 断点续传：原始 JSON 按 {app_id}_{cc}_{page}.json 落盘，已存在则跳过
    - 去重：同一 review id 只保留一条
    - 限速：默认 1 请求/秒
    - 只保留公开字段，丢弃用户名
"""

import argparse
import csv
import json
import os
import time
import urllib.request

RSS = ("https://itunes.apple.com/{cc}/rss/customerreviews/"
       "page={page}/id={app_id}/sortBy=mostRecent/json")
UA = {"User-Agent": "Mozilla/5.0 (academic research; contact: you@univ.edu)"}


def get_json(url, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            code = getattr(e, "code", None)
            print(f"    retry {attempt+1} [{code or type(e).__name__}]")
            time.sleep(4 + attempt * 4)
    return None


def entries_of(payload):
    if not payload:
        return []
    ent = payload.get("feed", {}).get("entry", [])
    if isinstance(ent, dict):
        ent = [ent]
    return [e for e in ent if isinstance(e, dict) and "im:rating" in e]


def parse_entry(e, app_id, cc):
    return {
        "app_id": app_id,
        "storefront": cc,
        "review_id": e.get("id", {}).get("label", ""),
        "date": e.get("updated", {}).get("label", ""),
        "rating": int(e.get("im:rating", {}).get("label", 0) or 0),
        "version": e.get("im:version", {}).get("label", ""),
        "title": e.get("title", {}).get("label", ""),
        "text": e.get("content", {}).get("label", ""),
        "votes": int(e.get("im:voteCount", {}).get("label", 0) or 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", default="apps.csv")
    ap.add_argument("--storefronts", nargs="+", default=["cn"])
    ap.add_argument("--pages", type=int, default=10)
    ap.add_argument("--out", default="data")
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    raw_dir = os.path.join(args.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    with open(args.apps, encoding="utf-8-sig") as f:
        apps = list(csv.DictReader(f))
    print(f"{len(apps)} 个 App × {len(args.storefronts)} 个区 × 最多 {args.pages} 页")

    for a in apps:
        app_id = a["app_id"]
        for cc in args.storefronts:
            got = 0
            for page in range(1, args.pages + 1):
                path = os.path.join(raw_dir, f"{app_id}_{cc}_{page}.json")
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as fh:
                        got += len(entries_of(json.load(fh)))
                    continue
                payload = get_json(RSS.format(cc=cc, page=page, app_id=app_id))
                ent = entries_of(payload)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(payload or {}, fh, ensure_ascii=False)
                got += len(ent)
                time.sleep(args.sleep)
                if not ent:
                    break
            print(f"  {app_id} [{cc}] {got} 条")

    seen, rows = set(), []
    for fn in sorted(os.listdir(raw_dir)):
        if not fn.endswith(".json"):
            continue
        parts = fn[:-5].split("_")
        if len(parts) != 3:
            continue
        app_id, cc, _ = parts
        with open(os.path.join(raw_dir, fn), encoding="utf-8") as fh:
            payload = json.load(fh)
        for e in entries_of(payload):
            rec = parse_entry(e, app_id, cc)
            key = (rec["app_id"], rec["review_id"])
            if rec["review_id"] and key not in seen:
                seen.add(key)
                rows.append(rec)

    out_jsonl = os.path.join(args.out, "reviews.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with_ver = sum(1 for r in rows if r["version"])
    print(f"\n合计 {len(rows)} 条（去重后），带版本号 {with_ver} 条 "
          f"({100*with_ver/max(1,len(rows)):.1f}%)")
    print(f"输出: {out_jsonl}")


if __name__ == "__main__":
    main()
