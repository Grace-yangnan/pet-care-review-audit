# -*- coding: utf-8 -*-
"""
aggregate_versions.py — 把 reviews.jsonl 聚合成版本级信号表。

用法:
    python aggregate_versions.py --reviews data/reviews.jsonl --out releases.csv

输出列:
    app_id, version, first_review, last_review, n_reviews, mean_rating,
    share_1star, share_low, text_share(>=10字), span_days
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime


def parse_date(s):
    # 例: "2026-12-12T00:41:14-07:00"
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default="data/reviews.jsonl")
    ap.add_argument("--out", default="releases.csv")
    ap.add_argument("--min-reviews", type=int, default=5)
    args = ap.parse_args()

    buckets = defaultdict(list)
    for line in open(args.reviews, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("version"):
            continue
        buckets[(r["app_id"], r["version"])].append(r)

    rows = []
    for (app_id, ver), rs in buckets.items():
        dates = [parse_date(r["date"]) for r in rs if parse_date(r["date"])]
        ratings = [r["rating"] for r in rs if r["rating"]]
        if len(rs) < args.min_reviews:
            continue
        rows.append({
            "app_id": app_id,
            "version": ver,
            "n_reviews": len(rs),
            "first_review": min(dates).date().isoformat() if dates else "",
            "last_review": max(dates).date().isoformat() if dates else "",
            "span_days": (max(dates) - min(dates)).days if dates else "",
            "mean_rating": round(statistics.mean(ratings), 2) if ratings else "",
            "share_1star": round(sum(1 for x in ratings if x == 1) / len(ratings), 3) if ratings else "",
            "share_low": round(sum(1 for x in ratings if x <= 2) / len(ratings), 3) if ratings else "",
            "text_share_ge10": round(sum(1 for r in rs if len(r["text"]) >= 10) / len(rs), 3),
        })

    rows.sort(key=lambda x: (x["app_id"], x["first_review"]))
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["app_id"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} 个版本（每个至少 {args.min_reviews} 条评论）→ {args.out}")
    by_app = defaultdict(int)
    for r in rows:
        by_app[r["app_id"]] += 1
    print(f"覆盖 {len(by_app)} 个 App，平均每个 App {len(rows)/max(1,len(by_app)):.1f} 个版本")


if __name__ == "__main__":
    main()
