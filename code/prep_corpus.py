# -*- coding: utf-8 -*-
"""Clean the collected reviews: privacy masking, duplicate grouping, script tagging, version mapping."""
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

RAW = "data_pet/reviews.jsonl"
OUT = "data_pet"


def load_apps():
    import csv
    with open("apps_pet.csv", encoding="utf-8-sig") as f:
        return {r["app_id"]: r for r in csv.DictReader(f)}


PHONE = re.compile(r"(\+?86[-\s]?)?1[3-9]\d{9}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://\S+")


def mask(text):
    text = PHONE.sub("[PHONE]", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = URL.sub("[URL]", text)
    return text


def norm(text):
    text = text.lower()
    text = re.sub(r"[\s\W_]+", "", text)
    return text


def script_of(text):
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", text))
    has_lat = bool(re.search(r"[A-Za-z]", text))
    if has_cjk and has_lat:
        return "mixed"
    if has_cjk:
        return "zh"
    if has_lat:
        return "en"
    return "none"


def jaccard(a, b, k=3):
    ga = {a[i:i + k] for i in range(len(a) - k + 1)}
    gb = {b[i:i + k] for i in range(len(b) - k + 1)}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def main():
    apps = load_apps()
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    rows = [r for r in rows if r.get("text", "").strip() or r.get("title", "").strip()]

    seen_key, groups, by_key = set(), [], {}
    out = []
    for r in rows:
        r["text"] = mask(r["text"])
        r["title"] = mask(r.get("title", ""))
        if len(r["text"]) < 2 and len(r["title"]) < 2:
            continue
        key = (r["app_id"], norm(r["text"] + r["title"]))
        if key in seen_key:
            continue
        seen_key.add(key)
        gid = hashlib.md5(f"{r['app_id']}|{key[1]}".encode()).hexdigest()[:10]
        r["group"] = gid
        r["script"] = script_of(r["text"])
        a = apps.get(r["app_id"], {})
        r["segment"] = a.get("segment", "other")
        r["app_name"] = a.get("name", "")
        out.append(r)

    # near-duplicate merge within app
    merged, parent = [], {}
    buckets = defaultdict(list)
    for r in out:
        n = norm(r["text"])[:120]
        dup = None
        for other in buckets[r["app_id"]]:
            if abs(len(other[0]) - len(n)) < 40 and jaccard(other[0], n) >= 0.9:
                dup = other[1]
                break
        if dup:
            parent[r["group"]] = dup
        else:
            buckets[r["app_id"]].append((n, r["group"]))
    def find(g):
        while g in parent:
            g = parent[g]
        return g
    for r in out:
        r["group"] = find(r["group"])

    # version coverage and release date proxy
    versions = defaultdict(Counter)
    for r in out:
        if r["version"]:
            versions[r["app_id"]][r["version"]] += 1
    with open(os.path.join(OUT, "reviews_clean.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "reviews": len(out),
        "groups": len({r["group"] for r in out}),
        "apps": len({r["app_id"] for r in out}),
        "segments": dict(Counter(r["segment"] for r in out)),
        "storefronts": dict(Counter(r["storefront"] for r in out)),
        "scripts": dict(Counter(r["script"] for r in out)),
        "ratings": dict(Counter(r["rating"] for r in out)),
        "with_version": sum(1 for r in out if r["version"]),
        "releases": sum(len(v) for v in versions.values()),
        "date_min": min(r["date"][:10] for r in out),
        "date_max": max(r["date"][:10] for r in out),
        "per_app": dict(Counter(r["app_id"] for r in out)),
    }
    json.dump(stats, open(os.path.join(OUT, "corpus_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_app"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
