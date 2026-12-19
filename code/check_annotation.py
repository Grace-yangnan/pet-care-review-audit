# -*- coding: utf-8 -*-
"""Check one returned annotation workbook for completeness and plausibility."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

DIMS = [f"D{i}" for i in range(1, 9)]
ROOT = Path(__file__).resolve().parents[1]


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workbook")
    ap.add_argument("--dir", default=str(ROOT / "gold"))
    a = ap.parse_args()
    gdir = Path(a.dir)
    wb = load_workbook(a.workbook, data_only=True)
    rows, problems, notes = [], [], []
    batches = [s for s in wb.sheetnames if s.startswith("第")]
    if not batches:
        raise SystemExit("未找到“第X批”工作表")

    for name in batches:
        ws = wb[name]
        head = [c.value for c in ws[1]]
        need = ["编号", "评论原文"] + DIMS + [f"S{i}" for i in range(1, 9)] + ["弃权"]
        miss = [c for c in need if c not in head]
        if miss:
            problems.append(f"{name} 缺列 {miss}")
            continue
        ix = {c: head.index(c) for c in need}
        n = 0
        for r in ws.iter_rows(min_row=2, values_only=True):
            if not r or not r[ix["编号"]]:
                continue
            n += 1
            rec = {"item_id": str(r[ix["编号"]]).strip(), "batch": name,
                   "text": r[ix["评论原文"]],
                   "abstain": r[ix["弃权"]]}
            for d in DIMS:
                rec[d] = r[ix[d]]
            for i in range(1, 9):
                rec[f"S{i}"] = r[ix[f"S{i}"]]
            rec["_row"] = r
            rows.append(rec)
        if n != 100:
            problems.append(f"{name} 有 {n} 行（应为 100）")

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("没有读到任何标注行")

    # identifiers
    dup = df.item_id[df.item_id.duplicated()].tolist()
    if dup:
        problems.append(f"编号重复 {dup[:8]}")
    sample = pd.read_csv(gdir / "gold_sample.csv", dtype={"item_id": str})
    gold_ids = set(sample.item_id)
    extra = sorted(set(df.item_id) - gold_ids)
    lack = sorted(gold_ids - set(df.item_id))
    if extra:
        problems.append(f"多出编号 {extra[:8]}")
    if lack:
        problems.append(f"缺少编号 {lack[:8]}")

    # text integrity
    ref = dict(zip(sample.item_id, sample["评论原文"].map(norm)))
    changed = [i for i, t in zip(df.item_id, df.text) if i in ref and norm(t) != ref[i]]
    if changed:
        problems.append(f"{len(changed)} 条原文被修改，例如 {changed[:5]}")

    # value validity (blank strings and numeric strings are normalised first)
    blank = lambda v: (v is None or (isinstance(v, float) and pd.isna(v))
                       or str(v).strip() == "")
    for d in DIMS:
        num = pd.to_numeric(df[d].map(lambda v: None if blank(v) else v), errors="coerce")
        bad = df.loc[num.isna() & ~df[d].map(blank), d]
        if len(bad):
            problems.append(f"{d} 有非 0/1 值 {len(bad)} 个: {bad.astype(str).tolist()[:5]}")
        df[d] = num

    for i in range(1, 9):
        s = f"S{i}"
        num = pd.to_numeric(df[s].map(lambda v: None if blank(v) else v), errors="coerce")
        bad = df.loc[num.isna() & ~df[s].map(blank), s]
        if len(bad):
            problems.append(f"{s} 有非 1–4 值 {len(bad)} 个: {bad.astype(str).tolist()[:5]}")
        df[s] = num
        m = (df[f"D{i}"] == 1) & df[s].isna()
        if m.any():
            problems.append(f"{int(m.sum())} 条 D{i}=1 未填严重度，例如 "
                            f"{df.loc[m, 'item_id'].head(5).tolist()}")
        m2 = (df[f"D{i}"] == 0) & df[s].notna()
        if m2.any():
            notes.append(f"{int(m2.sum())} 条 D{i}=0 却填了严重度（将被忽略）")

    ab_raw = df.abstain
    n_blank = int(ab_raw.map(blank).sum())
    df["abstain"] = pd.to_numeric(
        ab_raw.map(lambda v: 0 if blank(v) else v), errors="coerce")
    if n_blank:
        notes.append(f"{n_blank} 条弃权列为空，按 0（未弃权）处理")
    if df.abstain.isna().any():
        problems.append(f"弃权列有 {int(df.abstain.isna().sum())} 个非 0/1 值")

    # completeness and plausibility
    allzero = (df[DIMS].fillna(0).sum(axis=1) == 0) & (df.abstain == 0)
    if allzero.any():
        notes.append(f"{int(allzero.sum())} 条维度全 0 且未弃权（可能是漏判，需抽查）")
    abst = (df.abstain == 1)
    if abst.any():
        notes.append(f"弃权 {int(abst.sum())} 条（{abst.mean() * 100:.1f}%）")
    # straight-lining: identical dimension vectors in long runs
    vec = df[DIMS].fillna(0).astype(int).astype(str).agg("".join, axis=1)
    run, longest = 1, 1
    for i in range(1, len(vec)):
        run = run + 1 if vec.iloc[i] == vec.iloc[i - 1] else 1
        longest = max(longest, run)
    if longest >= 25:
        notes.append(f"最长连续相同维度模式 {longest} 条，建议抽查是否疲劳")
    # abstained but coded anyway
    m = abst & (df[DIMS].fillna(0).sum(axis=1) > 0)
    if m.any():
        notes.append(f"{int(m.sum())} 条弃权但仍标了维度（评分时弃权优先）")

    print(f"文件: {a.workbook}")
    print(f"条目: {len(df)}  批次: " + ", ".join(
        f"{k}={v}" for k, v in df.batch.value_counts().sort_index().items()))
    print(f"弃权: {int(abst.sum())} ({abst.mean() * 100:.1f}%)   "
          f"平均维度数: {df.loc[~abst, DIMS].fillna(0).sum(axis=1).mean():.2f}")
    print("\n维度  出现数  占比   严重度均值  缺严重度")
    for i, d in enumerate(DIMS, start=1):
        m = df[d] == 1
        sev = df.loc[m, f"S{i}"]
        share = m.mean() * 100
        print(f"{d}    {int(m.sum()):>4}   {share:>5.1f}%   "
              f"{(sev.mean() if len(sev) else float('nan')):>8.2f}   "
              f"{int(sev.isna().sum()):>4}")
    print("\n严重度分布:", df[[f"S{i}" for i in range(1, 9)]].stack()
          .value_counts().sort_index().to_dict())
    if problems:
        print("\n[错误]")
        for p in problems:
            print(" -", p)
    if notes:
        print("\n[提示]")
        for p in notes:
            print(" -", p)
    if not problems:
        print("\n结构校验通过，可以进入一致性计算。")
    out = gdir / (Path(a.workbook).stem + "_check.json")
    json.dump({"problems": problems, "notes": notes, "n": int(len(df)),
               "abstain": int(abst.sum())},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写入", out)


if __name__ == "__main__":
    main()
