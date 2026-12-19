# -*- coding: utf-8 -*-
"""
discover_apps.py — 从 App Store 搜索接口拉候选宠物类 App，过滤后导出 CSV。
零依赖：只用 Python 标准库 urllib。

用法:
    python discover_apps.py --out apps.csv --min-ratings 1000
"""

import argparse
import csv
import json
import time
import re
import urllib.parse
import urllib.request

SEARCH = "https://itunes.apple.com/search"
UA = {"User-Agent": "Mozilla/5.0 (academic research; contact: you@univ.edu)"}

TERMS_CN = ["宠物", "宠物医院", "宠物社区", "宠物用品", "宠物寄养",
            "宠物训练", "宠物洗澡", "宠物美容", "喂食器", "猫砂", "狗狗"]
TERMS_US = ["pet", "pet care", "pet health", "dog", "cat", "pet sitting",
            "pet grooming", "pet tracker", "smart feeder", "veterinary"]

PET_WORDS = ["宠物", "猫", "狗", "汪", "喵", "铲屎", "pet", "dog", "cat", "puppy",
             "kitten", "paw", "meow", "bark", "vet", "veterinary", "feeder", "litter"]
ALLOWED_GENRES = {"Health & Fitness", "Medical", "Lifestyle", "Shopping",
                  "Utilities", "Productivity", "Social Networking", "Food & Drink"}
BANNED_GENRES = {"Games", "Entertainment", "Music", "Photo & Video", "News",
                 "Books", "Reference", "Education", "Finance", "Sports", "Travel"}


def _hit(text, words):
    for w in words:
        if re.search(r"[a-z]", w):
            if re.search(r"\\b" + re.escape(w) + r"\\b", text):
                return True
        elif w in text:
            return True
    return False


def relevant(a, name_only=False):
    name = (a.get("trackName") or "").lower()
    desc = (a.get("description") or "")[:3000].lower()
    genre = a.get("primaryGenreName", "")
    if genre in BANNED_GENRES:
        return False
    if _hit(name, PET_WORDS):
        return True
    if name_only:
        return False
    if genre in ALLOWED_GENRES and _hit(desc, PET_WORDS):
        return True
    return False


CATEGORY_RULES = [
    ("health",    ["医院", "问诊", "兽医", "疫苗", "健康", "病历", "clinic", "vet", "health"]),
    ("service",   ["寄养", "上门", "洗澡", "美容", "遛", "训练", "sitter", "groom", "walk"]),
    ("device",    ["喂食", "饮水", "定位", "相机", "feeder", "tracker", "camera"]),
    ("commerce",  ["电商", "商城", "购买", "交易", "shop", "store", "market"]),
    ("community", ["社区", "社交", "论坛", "community", "social"]),
    ("record",    ["记录", "日记", "提醒", "档案", "journal", "log", "reminder"]),
]


def get_json(url, params=None, retries=3):
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"    retry {attempt+1}: {type(e).__name__}")
            time.sleep(2 + attempt * 2)
    return None


def classify(name, desc):
    text = (name + " " + desc).lower()
    for cat, kws in CATEGORY_RULES:
        if any(k in text for k in kws):
            return cat
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="apps.csv")
    ap.add_argument("--min-ratings", type=int, default=1000)
    ap.add_argument("--name-only", action="store_true")
    ap.add_argument("--terms", choices=["cn", "us", "both"], default="both")
    args = ap.parse_args()

    plan = []
    if args.terms in ("cn", "both"):
        plan += [("cn", t) for t in TERMS_CN]
    if args.terms in ("us", "both"):
        plan += [("us", t) for t in TERMS_US]

    seen = {}
    for country, term in plan:
        data = get_json(SEARCH, {"term": term, "country": country,
                                 "entity": "software", "limit": 200})
        results = (data or {}).get("results", [])
        print(f"[{country}] {term!r}: {len(results)} 条")
        for a in results:
            tid = a.get("trackId")
            if not tid:
                continue
            if not relevant(a, args.name_only):                                # 相关性过滤
                continue
            if a.get("userRatingCount", 0) < args.min_ratings:
                continue
            if tid in seen:
                seen[tid]["terms"] += "|" + term
                continue
            seen[tid] = {
                "app_id": tid,
                "name": a.get("trackName", ""),
                "genre": a.get("primaryGenreName", ""),
                "category": classify(a.get("trackName", ""), a.get("description", "")),
                "ratings": a.get("userRatingCount", 0),
                "avg_rating": round(a.get("averageUserRating", 0), 2),
                "version": a.get("version", ""),
                "updated": a.get("currentVersionReleaseDate", ""),
                "released": a.get("releaseDate", ""),
                "terms": term,
            }
        time.sleep(1.2)

    rows = sorted(seen.values(), key=lambda x: -x["ratings"])
    if rows:
        with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\n共 {len(rows)} 个候选（已排除游戏、评分 < {args.min_ratings}）→ {args.out}")
    for r in rows[:20]:
        print(f"  {r['ratings']:>8}  {r['category']:<10} {r['name'][:44]}")


if __name__ == "__main__":
    main()
