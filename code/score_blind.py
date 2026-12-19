# -*- coding: utf-8 -*-
"""Score the rating-blind LLM extraction against the adjudicated gold standard.

Usage:
    python scripts/score_extraction.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIMS = [f"D{i}" for i in range(1, 9)]


def band_of(score):
    if score is None:
        return 0
    if score < 0.4:
        return 1
    if score < 0.6:
        return 2
    if score < 0.8:
        return 3
    return 4


def kappa_binary(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round(float((po - pe) / (1 - pe)), 4) if pe < 1 else 0.0, round(po, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "gold"))
    args = ap.parse_args()
    gdir = Path(args.dir)
    gold = pd.read_csv(gdir / "final_gold.csv", dtype={"item_id": str})
    meta = pd.read_csv(gdir / "gold_sample_meta.csv", dtype={"item_id": str, "review_id": str})
    meta["item_id"] = meta["item_id"].astype(str)
    gold["item_id"] = gold["item_id"].astype(str)
    gold = gold.merge(meta[["item_id", "review_id"]], on="item_id", how="left")
    gold["review_id"] = gold["review_id"].astype(str)
    if gold.review_id.isna().any():
        raise SystemExit("final_gold.csv 中有编号在 gold_sample_meta.csv 中找不到")

    ext = {}
    for line in open(ROOT / "gold" / "blind_extracted.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if "dims" in e:
            ext[e["review_id"]] = e
    gold["present_m"] = [int(d in ext.get(rid, {}).get("dims", {})) for rid, d in
                         zip(gold.review_id, gold.dim)]
    gold["score_m"] = [float(ext.get(rid, {}).get("dims", {}).get(d, 0.0)) for rid, d in
                       zip(gold.review_id, gold.dim)]
    gold["band_m"] = [band_of(s) if p else 0 for s, p in zip(gold.score_m, gold.present_m)]

    res = {"n_items": int(gold.item_id.nunique()), "dims": {}}
    for d in DIMS:
        g = gold[gold.dim == d]
        tp = int(((g.present == 1) & (g.present_m == 1)).sum())
        fp = int(((g.present == 0) & (g.present_m == 1)).sum())
        fn = int(((g.present == 1) & (g.present_m == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        kap, po = kappa_binary(g.present, g.present_m)
        both = g[(g.present == 1) & (g.present_m == 1)]
        band_stats = {}
        if len(both):
            diff = (both.band_m - both.band).astype(int)
            band_stats = {
                "n": int(len(both)),
                "exact": round(float((diff == 0).mean()), 4),
                "within1": round(float((diff.abs() <= 1).mean()), 4),
                "mae": round(float(diff.abs().mean()), 3),
                "bias": round(float(diff.mean()), 3),
            }
        res["dims"][d] = {
            "gold_positive": int(g.present.sum()),
            "model_positive": int(g.present_m.sum()),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "presence_kappa": kap, "presence_agreement": po,
            "severity": band_stats,
        }

    # item-level coverage and abstention
    item = gold.groupby("item_id").agg(gold_dim=("present", "sum"),
                                       model_dim=("present_m", "sum")).reset_index()
    res["coverage"] = {
        "share_any_gold": round(float((item.gold_dim > 0).mean()), 4),
        "share_any_model": round(float((item.model_dim > 0).mean()), 4),
        "mean_dims_gold": round(float(item.gold_dim.mean()), 3),
        "mean_dims_model": round(float(item.model_dim.mean()), 3),
        "exact_dim_count": round(float((item.gold_dim == item.model_dim).mean()), 4),
    }
    pooled = gold[["present", "present_m"]].values
    res["presence_pooled_kappa"], res["presence_pooled_agreement"] = kappa_binary(
        pooled[:, 0], pooled[:, 1])
    res["macro_f1"] = round(float(np.mean([v["f1"] for v in res["dims"].values()])), 4)

    json.dump(res, open(gdir / "extraction_scores_blind.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"{'dim':4}{'gold':>6}{'model':>6}{'P':>7}{'R':>7}{'F1':>7}{'kappa':>8}{'sevN':>6}{'exact':>7}")
    for d in DIMS:
        v = res["dims"][d]
        s = v["severity"]
        print(f"{d:4}{v['gold_positive']:>6}{v['model_positive']:>6}{v['precision']:>7.3f}"
              f"{v['recall']:>7.3f}{v['f1']:>7.3f}{v['presence_kappa']:>8.3f}"
              f"{s.get('n', 0):>6}{s.get('exact', 0):>7.3f}")
    print(json.dumps({k: res[k] for k in ("macro_f1", "presence_pooled_kappa", "coverage")},
                     ensure_ascii=False, indent=1))
    print(f"\n已生成 {gdir / 'extraction_scores.json'}")


if __name__ == "__main__":
    main()
