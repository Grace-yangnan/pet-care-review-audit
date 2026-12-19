# -*- coding: utf-8 -*-
"""Inter-annotator agreement for the 400-review gold standard, and the adjudication sheet.

Usage:
    python scripts/compute_agreement.py
    python scripts/compute_agreement.py --a gold/annotator_A.xlsx --b gold/annotator_B.xlsx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
DIMS = [f"D{i}" for i in range(1, 9)]


def _int(v, allowed):
    """Parse a cell that may be int, float or numeric string; None if blank/invalid."""
    if v is None:
        return None
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return int(s) if s in {str(a) for a in allowed} else None


def read_sheet(path):
    wb = load_workbook(path, data_only=True)
    need = ["编号", "评论原文"] + DIMS + [f"S{i}" for i in range(1, 9)] + ["弃权"]
    frames = []
    blank_abstain = 0
    blank_dims = []
    for name in wb.sheetnames:
        ws = wb[name]
        head = [c.value for c in ws[1]]
        if not head or "编号" not in head or "评论原文" not in head:
            continue
        miss = [c for c in need if c not in head]
        if miss:
            raise SystemExit(f"{path} 的“{name}”表缺列: {miss}")
        idx = {c: head.index(c) for c in need}
        rows = []
        for r in ws.iter_rows(min_row=2, values_only=True):
            if not r or not r[idx["编号"]]:
                continue
            rec = {"item_id": str(r[idx["编号"]]).strip(), "text": r[idx["评论原文"]],
                   "batch": name}
            for d in DIMS:
                rec[d] = _int(r[idx[d]], (0, 1))
                if rec[d] is None:
                    rec[d] = 0
                    blank_dims.append(rec["item_id"])
            for i in range(1, 9):
                rec[f"S{i}"] = _int(r[idx[f"S{i}"]], (1, 2, 3, 4))
            ab = r[idx["弃权"]]
            if ab is None or str(ab).strip() == "":
                rec["abstain"] = 0
                blank_abstain += 1
            else:
                rec["abstain"] = _int(ab, (0, 1))
            rows.append(rec)
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        raise SystemExit(f"{path} 未找到含“编号/评论原文”的批次表")
    df = pd.concat(frames, ignore_index=True)
    if blank_abstain:
        print(f"  提示: {blank_abstain} 条弃权列为空，按 0（未弃权）处理")
    dup = df.item_id[df.item_id.duplicated()].tolist()
    if dup:
        raise SystemExit(f"{path} 编号重复: {dup[:8]}")
    bad = df[df[DIMS].isna().any(axis=1)]["item_id"].tolist()
    if bad:
        raise SystemExit(f"{path} 有 {len(bad)} 行维度未填 0/1，例如 {bad[:8]}")
    if blank_dims:
        print(f"  提示: {len(set(blank_dims))} 行共 {len(blank_dims)} 个维度单元格为空，"
              f"按未勾选=0 处理，例如 {sorted(set(blank_dims))[:6]}")
    if df["abstain"].isna().any():
        raise SystemExit(f"{path} 有弃权列未填")
    # severity blanks are allowed only where presence is 0; flag the opposite case
    for d in DIMS:
        m = (df[d] == 1) & df[f"S{d[1]}"].isna()
        if m.any():
            raise SystemExit(f"{path} 有 {int(m.sum())} 条 D{d}=1 但未填严重度，例如 "
                             f"{df.loc[m, 'item_id'].head(5).tolist()}")
    return df


def kappa_binary(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    po = (a == b).mean()
    pa1, pb1 = a.mean(), b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    k = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {"po": round(float(po), 4), "kappa": round(float(k), 4),
            "pabak": round(float(2 * po - 1), 4), "n": int(n)}


def kappa_weighted(a, b, quadratic=False, k=4):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    O = np.zeros((k, k))
    for x, y in zip(a.astype(int), b.astype(int)):
        O[x - 1, y - 1] += 1
    O = O / n
    r, c = O.sum(1), O.sum(0)
    E = np.outer(r, c)
    W = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) / (k - 1)) ** 2 if quadratic else abs(i - j) / (k - 1)
    po = 1 - (W * O).sum()
    pe = 1 - (W * E).sum()
    kw = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {"kappa": round(float(kw), 4), "po": round(float(po), 4), "n": int(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "gold"))
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="")
    ap.add_argument("--force-adjudication", action="store_true",
                    help="允许覆盖已有裁决内容的 adjudication.xlsx")
    args = ap.parse_args()
    gdir = Path(args.dir)
    A = read_sheet(args.a or gdir / "annotator_A.xlsx")
    B = read_sheet(args.b or gdir / "annotator_B.xlsx")
    m = A.merge(B, on="item_id", suffixes=("_A", "_B"))
    if len(m) != len(A) or len(m) != len(B):
        raise SystemExit(f"编号不一致：A={len(A)} B={len(B)} 合并={len(m)}")

    res = {"n_items": int(len(m)), "dims": {}, "severity": {}, "abstain": {}}
    for d in DIMS:
        res["dims"][d] = kappa_binary(m[f"{d}_A"], m[f"{d}_B"])
        both = (m[f"{d}_A"] == 1) & (m[f"{d}_B"] == 1)
        if both.sum() > 1:
            ka, kb = m.loc[both, f"S{d[1]}_A"], m.loc[both, f"S{d[1]}_B"]
            res["severity"][d] = {
                "linear": kappa_weighted(ka, kb),
                "quadratic": kappa_weighted(ka, kb, quadratic=True),
                "n_both": int(both.sum()),
            }
        else:
            res["severity"][d] = {"n_both": int(both.sum())}
    pooled_a = m[[f"{d}_A" for d in DIMS]].values.ravel()
    pooled_b = m[[f"{d}_B" for d in DIMS]].values.ravel()
    res["presence_pooled"] = kappa_binary(pooled_a, pooled_b)
    res["abstain"] = kappa_binary(m["abstain_A"].fillna(0), m["abstain_B"].fillna(0))
    res["prevalence"] = {d: {"A": round(float(m[f"{d}_A"].mean()), 4),
                             "B": round(float(m[f"{d}_B"].mean()), 4)} for d in DIMS}

    rows = []
    for _, r in m.iterrows():
        for d in DIMS:
            pa, pb = int(r[f"{d}_A"]), int(r[f"{d}_B"])
            sa, sb = r.get(f"S{d[1]}_A"), r.get(f"S{d[1]}_B")
            if pa != pb:
                kind = "出现分歧"
            elif pa == 1 and sa != sb:
                kind = "严重度分歧" if abs(int(sa) - int(sb)) == 1 else "档差≥2"
            else:
                continue
            rows.append({"编号": r["item_id"], "维度": d, "评论原文": r["text_A"],
                         "A出现": pa, "A严重度": sa, "B出现": pb, "B严重度": sb, "类型": kind,
                         "裁决出现": "", "裁决严重度": "", "裁决说明": ""})
    dis = pd.DataFrame(rows)
    out_x = gdir / "adjudication.xlsx"
    if out_x.exists() and not args.force_adjudication:
        try:
            old = pd.read_excel(out_x, sheet_name="裁决")
            done = int(old["裁决出现"].notna().sum()) if "裁决出现" in old else 0
        except Exception:
            done = 0
        if done:
            raise SystemExit(f"{out_x} 已有 {done} 行裁决内容，重跑会清空。"
                             f"如确认要重建裁决表，加 --force-adjudication")
    with pd.ExcelWriter(out_x, engine="openpyxl") as w:
        dis.to_excel(w, sheet_name="裁决", index=False)
        pd.DataFrame({
            "说明": ["填写方法",
                   "1. 只裁决本表列出的分歧；未列出的条目以两位标注者一致结果为准。",
                   "2. “裁决出现”填 0/1；“裁决严重度”仅在出现=1 时填 1–4。",
                   "3. 依据评论原文与《标注指南》，不参考模型输出；无法达成一致时由第三人决定并在“裁决说明”记录理由。",
                   "4. 填完后运行 python scripts/finalize_gold.py 生成最终金标准。",
                   "5. 若某条评论原文含换行，请保持原样，不要修改。"]}).to_excel(
            w, sheet_name="填写说明", index=False)
    res["disagreements"] = {
        "total": int(len(dis)),
        "presence": int((dis["类型"] == "出现分歧").sum()) if len(dis) else 0,
        "severity": int((dis["类型"] != "出现分歧").sum()) if len(dis) else 0,
        "share_of_cells": round(len(dis) / (400 * 8), 4),
    }
    json.dump(res, open(gdir / "agreement.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\n裁决表: {out_x}  ({len(dis)} 处分歧)")


if __name__ == "__main__":
    main()
