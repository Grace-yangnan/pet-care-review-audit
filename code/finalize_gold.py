# -*- coding: utf-8 -*-
"""Merge the two annotation sheets and the adjudication sheet into the final gold standard.

Usage:
    python scripts/finalize_gold.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_agreement import DIMS, _int, read_sheet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "gold"))
    ap.add_argument("--check", action="store_true", help="只报告裁决进度，不生成 final_gold.csv")
    args = ap.parse_args()
    gdir = Path(args.dir)
    A = read_sheet(gdir / "annotator_A.xlsx")
    B = read_sheet(gdir / "annotator_B.xlsx")
    m = A.merge(B, on="item_id", suffixes=("_A", "_B"))
    adj_p = gdir / "adjudication.xlsx"
    adj = pd.read_excel(adj_p, sheet_name="裁决") if adj_p.exists() else pd.DataFrame()
    if len(adj):
        adj["编号"] = adj["编号"].astype(str).str.strip()
        adj["维度"] = adj["维度"].astype(str).str.strip()

    out, missing = [], []
    for _, r in m.iterrows():
        for d in DIMS:
            pa, pb = int(r[f"{d}_A"]), int(r[f"{d}_B"])
            sa, sb = r.get(f"S{d[1]}_A"), r.get(f"S{d[1]}_B")
            rec = {"item_id": r["item_id"], "dim": d}
            if pa == pb:
                rec.update(present=pa, band=(int(sa) if pa == 1 else 0), source="agree")
            else:
                rec.update(present=None, band=None, source="adjudicated")
            if pa == 1 and pb == 1 and int(sa) != int(sb):
                rec.update(band=None, source="adjudicated")
            if rec["present"] is None or (rec["present"] == 1 and rec["band"] is None):
                hit = adj[(adj["编号"] == r["item_id"]) & (adj["维度"] == d)]
                if len(hit) != 1:
                    missing.append(f"{r['item_id']}/{d}")
                    continue
                pres = _int(hit.iloc[0]["裁决出现"], (0, 1))
                band = _int(hit.iloc[0]["裁决严重度"], (1, 2, 3, 4))
                if pres is None:
                    missing.append(f"{r['item_id']}/{d}(出现未裁决)")
                    continue
                rec["present"] = pres
                if rec["present"] == 1:
                    if band is None:
                        missing.append(f"{r['item_id']}/{d}(严重度未裁决)")
                        continue
                    rec["band"] = band
                else:
                    rec["band"] = 0
            out.append(rec)

    if args.check:
        total = len(adj)
        print(f"裁决表共 {total} 格，已完成 {total - len(missing)} 格，剩余 {len(missing)} 格")
        if total:
            adj["_k"] = adj["编号"].astype(str).str.strip() + "/" + adj["维度"].astype(str).str.strip()
            rem = {s.split("(")[0] for s in missing}
            left = adj[adj["_k"].isin(rem)]
            print("\n剩余按类型：")
            print(left["类型"].value_counts().to_string())
            print("\n剩余按维度：")
            print(left["维度"].value_counts().to_string())
            bad = adj[(adj["裁决出现"].apply(lambda v: _int(v, (0, 1))) == 0)
                      & (adj["裁决严重度"].notna())]
            print(f"\n注意：出现=0 但填了严重度的行 {len(bad)} 条"
                  f"{'：' + ', '.join(bad['_k'].head(8)) if len(bad) else ''}")
        raise SystemExit(0)

    if missing:
        raise SystemExit(f"仍有 {len(missing)} 处未裁决，例如 {missing[:8]}；"
                         f"请在 gold/adjudication.xlsx 中补齐后重跑")

    final = pd.DataFrame(out)
    final.to_csv(gdir / "final_gold.csv", index=False, encoding="utf-8-sig")
    summary = {
        "items": int(final.item_id.nunique()),
        "cells": int(len(final)),
        "positive": int((final.present == 1).sum()),
        "adjudicated_cells": int((final.source == "adjudicated").sum()),
        "by_dim_present": {d: int(((final.dim == d) & (final.present == 1)).sum()) for d in DIMS},
        "band_counts": final[final.present == 1].band.value_counts().sort_index().to_dict(),
    }
    print(pd.Series(summary).to_string())
    print(f"\n已生成 {gdir / 'final_gold.csv'}")


if __name__ == "__main__":
    main()
