# -*- coding: utf-8 -*-
"""Evidence audit, ranking stability, release-window effects and escalation audit."""
import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

DIMS = [f"D{i}" for i in range(8, 0, -1)]
DIMS = [f"D{i}" for i in range(1, 9)]
OUT = "data_pet"


def load():
    clean = {}
    for line in open(f"{OUT}/reviews_clean.jsonl", encoding="utf-8"):
        r = json.loads(line)
        clean[r["review_id"]] = r
    rows, ev_total, ev_ok = [], 0, 0
    ev_by_dim = {d: [0, 0] for d in DIMS}
    no_ev = 0
    for line in open(f"{OUT}/extracted.jsonl", encoding="utf-8"):
        e = json.loads(line)
        c = clean.get(e["review_id"], {})
        e["text"] = (c.get("title", "") + " " + c.get("text", "")).strip()
        e["app_name"] = c.get("app_name", "")
        e["len"] = len(e["text"])
        flat = re.sub(r"\s+", "", e["text"])
        for d in DIMS:
            e[d] = 1 if d in e.get("dims", {}) else 0
            e[d + "_s"] = float(e.get("dims", {}).get(d, 0))
            if e[d]:
                span = re.sub(r"\s+", "", str(e.get("evidence", {}).get(d, "")))
                ok = bool(span) and span in flat
                ev_by_dim[d][0] += 1
                ev_by_dim[d][1] += int(ok)
                ev_total += 1
                ev_ok += int(ok)
        rows.append(e)
    return pd.DataFrame(rows), ev_total, ev_ok, ev_by_dim


def ahp():
    pri = {"D1": .18, "D2": .24, "D3": .15, "D4": .11, "D5": .08,
           "D6": .12, "D7": .09, "D8": .05, "rating": .10, "volume": .04}
    names = list(pri)
    A = np.array([[pri[a] / pri[b] for b in names] for a in names])
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    cr = (vals[k].real - len(names)) / (len(names) - 1) / 0.58
    return dict(zip(names, w)), abs(cr)


def entropy(mat):
    X = mat.astype(float)
    X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12) + 1e-9
    P = X / X.sum(0)
    e = -(P * np.log(P)).sum(0) / math.log(len(X))
    d = 1 - e
    return d / d.sum()


def app_matrix(df):
    apps = []
    for (aid, seg), g in df.groupby(["app_id", "segment"]):
        row = {"app_id": aid, "segment": seg, "n": len(g),
               "rating": g.rating.mean(), "volume": math.log1p(len(g))}
        for d in DIMS:
            m = g[d] == 1
            row[d] = (m.mean() * g.loc[m, d + "_s"].mean()) if m.any() else 0.0
        apps.append(row)
    return pd.DataFrame(apps).set_index("app_id")


def rank_segments(ap, w_ahp, mode="combined", rng=None):
    out = {}
    for seg, g in ap.groupby("segment"):
        cols = DIMS + ["rating", "volume"]
        M = g[cols].copy()
        M["rating"] = 1 - (M["rating"] - M["rating"].min()) / (M["rating"].max() - M["rating"].min() + 1e-9)
        E = entropy(M.values) if len(g) > 1 else np.ones(len(cols)) / len(cols)
        wa = np.array([w_ahp[c] for c in cols])
        if mode == "entropy":
            w = E
        elif mode == "ahp":
            w = wa / wa.sum()
        elif mode == "perturb":
            w = E * wa * rng.uniform(0.8, 1.2, len(cols))
        else:
            w = E * wa
        w = w / w.sum()
        Z = M.values / np.sqrt((M.values ** 2).sum(0) + 1e-12)
        V = Z * w
        dp = np.sqrt(((V - V.max(0)) ** 2).sum(1))
        dn = np.sqrt(((V - V.min(0)) ** 2).sum(1))
        C = dn / (dp + dn + 1e-12)
        out[seg] = pd.Series(C, index=g.index)
    return out


def mean_tau(a, b):
    taus = []
    for seg in a:
        if seg in b and len(a[seg]) > 2:
            taus.append(stats.kendalltau(a[seg].rank(), b[seg].rank()).correlation)
    return float(np.mean(taus))


def main():
    df, ev_total, ev_ok, ev_by_dim = load()
    res = {}

    # ---- corpus and duplicate statistics
    raw = [json.loads(l) for l in open(f"{OUT}/reviews.jsonl", encoding="utf-8")]
    norm = lambda s: re.sub(r"[\s\W_]+", "", s.lower())
    keys = [norm((r.get("text", "") or "") + (r.get("title", "") or "")) for r in raw]
    keys = [k for k in keys if k]
    total_raw = len(raw)
    distinct = len(set(keys))
    res["dedup"] = {
        "raw": total_raw,
        "kept": int(len(df)),
        "distinct_texts": distinct,
        "repeat_share": round(1 - distinct / max(1, total_raw), 4),
        "median_reviews_per_app": float(df.groupby("app_id").size().median()),
        "share_under_10_chars": round(float((df.len < 10).mean()), 4),
        "share_with_version": round(float((df.version != "").mean()), 4),
        "groups": int(df.group.nunique()),
        "duplicate_rows": int(len(df) - df.group.nunique()),
    }

    # ---- evidence audit
    res["evidence"] = {
        "mentions": ev_total,
        "verbatim": ev_ok,
        "verbatim_rate": round(ev_ok / max(1, ev_total), 4),
        "abstain_share": round(float(df.abstain.mean()), 4),
        "share_with_dim": round(float((df[DIMS].sum(axis=1) > 0).mean()), 4),
        "mean_dims": round(float(df[DIMS].sum(axis=1).mean()), 3),
        "mean_dims_severe": round(float(df.loc[df.rating <= 2, DIMS].sum(axis=1).mean()), 3),
        "severe_share_with_dim": round(float((df.loc[df.rating <= 2, DIMS].sum(axis=1) > 0).mean()), 4),
        "by_dim": {d: {"mentions": ev_by_dim[d][0],
                       "verbatim_rate": round(ev_by_dim[d][1] / max(1, ev_by_dim[d][0]), 4)}
                   for d in DIMS},
    }

    # ---- stability
    ap = app_matrix(df)
    w_ahp, cr = ahp()
    base = rank_segments(ap, w_ahp, "combined")
    ent = rank_segments(ap, w_ahp, "entropy")
    ah = rank_segments(ap, w_ahp, "ahp")
    rng = np.random.default_rng(20261213)
    pert = [mean_tau(base, rank_segments(ap, w_ahp, "perturb", rng)) for _ in range(200)]
    # bootstrap reviews within app
    boots = []
    rng2 = np.random.default_rng(20261213)
    idx_by_app = {aid: g.index.to_numpy() for aid, g in df.groupby("app_id")}
    for _ in range(100):
        pick = np.concatenate([rng2.choice(ix, len(ix), replace=True)
                               for ix in idx_by_app.values()])
        samp = df.loc[pick].reset_index(drop=True)
        boots.append(mean_tau(base, rank_segments(app_matrix(samp), w_ahp, "combined")))
    res["stability"] = {
        "tau_entropy": round(mean_tau(base, ent), 3),
        "tau_ahp": round(mean_tau(base, ah), 3),
        "tau_perturb_mean": round(float(np.mean(pert)), 3),
        "tau_perturb_min": round(float(np.min(pert)), 3),
        "tau_bootstrap_mean": round(float(np.mean(boots)), 3),
        "tau_bootstrap_min": round(float(np.min(boots)), 3),
    }

    # ---- release window: 14 days after vs 28 days before
    df["dt"] = pd.to_datetime(df.date, errors="coerce", utc=True)
    diffs = {d: [] for d in DIMS}
    share_up = {d: 0 for d in DIMS}
    nrel = 0
    for aid, ga in df.groupby("app_id"):
        ga = ga.sort_values("dt")
        for ver, gv in ga[ga.version != ""].groupby("version"):
            start = gv.dt.min()
            pre = ga[(ga.dt < start) & (ga.dt >= start - pd.Timedelta(days=28))]
            post = ga[(ga.dt >= start) & (ga.dt < start + pd.Timedelta(days=14))]
            if len(pre) < 8 or len(post) < 8:
                continue
            nrel += 1
            for d in DIMS:
                diff = post[d].mean() - pre[d].mean()
                diffs[d].append(diff)
                share_up[d] += int(diff > 0)
    res["release_window"] = {
        "releases": nrel,
        "by_dim": {d: {"median_diff": round(float(np.median(diffs[d])), 4),
                       "share_up": round(share_up[d] / max(1, len(diffs[d])), 3),
                       "wilcoxon_p": float(stats.wilcoxon(diffs[d]).pvalue) if len(diffs[d]) > 5 else None}
                   for d in DIMS},
    }

    # segment-specific release effects for the two release-sensitive dimensions
    seg_rel = {}
    for seg in df.segment.unique():
        ds = df[df.segment == seg]
        loc = {d: [] for d in ("D1", "D5")}
        for aid, ga in ds.groupby("app_id"):
            ga = ga.sort_values("dt")
            for ver, gv in ga[ga.version != ""].groupby("version"):
                start = gv.dt.min()
                pre = ga[(ga.dt < start) & (ga.dt >= start - pd.Timedelta(days=28))]
                post = ga[(ga.dt >= start) & (ga.dt < start + pd.Timedelta(days=14))]
                if len(pre) < 8 or len(post) < 8:
                    continue
                for d in loc:
                    loc[d].append(post[d].mean() - pre[d].mean())
        seg_rel[seg] = {d: {"n": len(loc[d]),
                            "median_diff": round(float(np.median(loc[d])), 4) if loc[d] else 0,
                            "share_up": round(float(np.mean([x > 0 for x in loc[d]])), 3) if loc[d] else 0,
                            "p": float(stats.wilcoxon(loc[d]).pvalue) if len(loc[d]) > 5 else None}
                        for d in loc}
    res["release_window"]["by_segment"] = seg_rel

    # high-severity mentions and escalation cells
    hi = {}
    for d in DIMS:
        m = df[d + "_s"] >= 0.8
        hi[d] = {"mentions": int(m.sum()),
                 "share_of_reviews": round(float(m.mean()), 4)}
    cells_hi = []
    for (aid, seg), g in df.groupby(["app_id", "segment"]):
        for d in DIMS:
            k = int(((g[d] == 1) & (g[d + "_s"] >= 0.8)).sum())
            if k:
                cells_hi.append({"app_id": aid, "segment": seg, "dim": d, "n_hi": k})
    ch = pd.DataFrame(cells_hi)

    # ---- escalation audit: app-dimension cells
    cells = []
    for (aid, seg), g in df.groupby(["app_id", "segment"]):
        for d in DIMS:
            m = g[d] == 1
            if m.sum() == 0:
                continue
            cells.append({"app_id": aid, "segment": seg, "dim": d, "n": int(m.sum()),
                          "share": round(float(m.mean()), 4),
                          "severity": round(float(g.loc[m, d + "_s"].mean()), 3)})
    cd = pd.DataFrame(cells)
    strong = cd[cd.n >= 5]
    res["escalation"] = {
        "cells_total": int(len(cd)),
        "cells_min5": int(len(strong)),
        "cells_sev80": int((strong.severity >= 0.8).sum()),
        "cells_sev80_by_dim": strong[strong.severity >= 0.8].dim.value_counts().to_dict(),
        "d2_cells": int(((strong.dim == "D2") & (strong.severity >= 0.8)).sum()),
        "d6_cells": int(((strong.dim == "D6") & (strong.severity >= 0.8)).sum()),
        "high_severity": hi,
        "cells_with_high": int(len(ch)),
        "cells_with_high_ge3": int((ch.n_hi >= 3).sum()) if len(ch) else 0,
        "top_cells": strong.sort_values(["severity", "n"], ascending=False)
                          .head(12).to_dict("records"),
        "median_cell_share": round(float(strong.share.median()), 3),
    }

    json.dump(res, open(f"{OUT}/validation.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("dedup", "evidence", "stability", "release_window")},
                     ensure_ascii=False, indent=1)[:4000])
    print("escalation:", json.dumps(res["escalation"], ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
