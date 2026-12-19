# -*- coding: utf-8 -*-
"""Compute the paper's empirical results from the extracted corpus."""
import json
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats

DIMS = [f"D{i}" for i in range(1, 9)]
OUT = "data_pet"


def load():
    clean = {}
    for line in open(f"{OUT}/reviews_clean.jsonl", encoding="utf-8"):
        r = json.loads(line)
        clean[r["review_id"]] = r
    rows = []
    for line in open(f"{OUT}/extracted.jsonl", encoding="utf-8"):
        e = json.loads(line)
        c = clean.get(e["review_id"], {})
        e["text"] = (c.get("title", "") + " " + c.get("text", "")).strip()
        e["app_name"] = c.get("app_name", "")
        e["len"] = len(e["text"])
        for d in DIMS:
            e[d] = 1 if d in e.get("dims", {}) else 0
            e[d + "_s"] = float(e.get("dims", {}).get(d, 0))
        rows.append(e)
    return pd.DataFrame(rows)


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


def main():
    df = load()
    res = {}
    n = len(df)
    res["corpus"] = {
        "reviews": int(n),
        "apps": int(df.app_id.nunique()),
        "groups": int(df.group.nunique()),
        "releases": int(df[df.version != ""][["app_id", "version"]].drop_duplicates().shape[0]),
        "segments": df.segment.value_counts().to_dict(),
        "storefronts": df.storefront.value_counts().to_dict(),
        "ratings": df.rating.value_counts().sort_index().to_dict(),
        "median_len_zh": int(df[df.text.fillna("").str.contains("[\u4e00-\u9fff]")].len.median()),
        "median_len_en": int(df[~df.text.fillna("").str.contains("[\u4e00-\u9fff]")].len.median()),
        "severe_share": round((df.rating <= 2).mean(), 4),
        "date_min": df.date.min()[:10],
        "date_max": df.date.max()[:10],
    }

    # prevalence and severity
    sev = df.rating <= 2
    prev = {}
    for d in DIMS:
        m = df[d] == 1
        prev[d] = {
            "share": round(m.mean(), 4),
            "share_severe": round(df.loc[sev, d].mean(), 4),
            "severity_mean": round(df.loc[m, d + "_s"].mean(), 3) if m.any() else 0,
            "severity_severe": round(df.loc[sev & m, d + "_s"].mean(), 3) if (sev & m).any() else 0,
        }
    res["prevalence"] = prev
    by_seg = {}
    for seg, g in df.groupby("segment"):
        by_seg[seg] = {d: round((g[d] == 1).mean(), 4) for d in DIMS}
        by_seg[seg]["_n"] = int(len(g))
    res["prevalence_by_segment"] = by_seg

    # logistic regression on severe rating
    import statsmodels.api as sm
    X = df[DIMS].astype(float)
    X["us"] = (df.storefront == "us").astype(float)
    X["loglen"] = np.log1p(df.len)
    seg_d = pd.get_dummies(df.segment, drop_first=True).astype(float)
    X = pd.concat([X, seg_d], axis=1)
    X = sm.add_constant(X)
    y = sev.astype(int)
    try:
        fit = sm.Logit(y, X).fit(disp=0, cov_type="cluster",
                                 cov_kwds={"groups": df.group}, maxiter=200)
        res["logit"] = {"n": int(len(df)),
                        "rows": {k: {"or": round(math.exp(v), 3),
                                     "lo": round(math.exp(fit.conf_int().loc[k, 0]), 3),
                                     "hi": round(math.exp(fit.conf_int().loc[k, 1]), 3),
                                     "p": float(fit.pvalues[k])}
                                 for k, v in fit.params.items()}}
    except Exception as e:
        res["logit"] = {"error": str(e)[:200]}

    # app-level matrix: dimension signals + metadata
    apps = []
    for (aid, seg), g in df.groupby(["app_id", "segment"]):
        row = {"app_id": aid, "app_name": g.app_name.iloc[0], "segment": seg,
               "n": len(g), "rating": g.rating.mean(),
               "volume": math.log1p(len(g)),
               "releases": g[g.version != ""].version.nunique()}
        for d in DIMS:
            m = g[d] == 1
            row[d] = (m.mean() * g.loc[m, d + "_s"].mean()) if m.any() else 0.0
        g2 = g.sort_values("date")
        half = len(g2) // 2
        row["trend"] = (g2.rating.iloc[half:].mean() - g2.rating.iloc[:half].mean()) if half > 5 else 0.0
        apps.append(row)
    ap = pd.DataFrame(apps).set_index("app_id")
    res["apps"] = ap.round(4).reset_index().to_dict("records")

    # global entropy weights (used by the release-level index)
    cols_all = DIMS + ["rating", "volume"]
    M_all = ap[cols_all].copy()
    M_all["rating"] = 1 - (M_all["rating"] - M_all["rating"].min()) / (M_all["rating"].max() - M_all["rating"].min() + 1e-9)
    E_all = entropy(M_all.values)
    res["weights"] = {c: round(float(x), 4) for c, x in zip(cols_all, E_all)}

    # weights and TOPSIS within segment (entropy computed inside each segment)
    w_ahp, cr = ahp()
    res["ahp"] = {"weights": {k: round(v, 4) for k, v in w_ahp.items()}, "cr": round(cr, 4)}
    topsis = []
    seg_weights = {}
    for seg, g in ap.groupby("segment"):
        cols = DIMS + ["rating", "volume"]
        M = g[cols].copy()
        # risk direction: rating low is risky -> invert
        M["rating"] = 1 - (M["rating"] - M["rating"].min()) / (M["rating"].max() - M["rating"].min() + 1e-9)
        E = entropy(M.values)
        seg_weights[seg] = {c: round(float(x), 4) for c, x in zip(cols, E)}
        wa = np.array([w_ahp[c] for c in cols])
        w = E * wa
        w = w / w.sum()
        Z = M.values / np.sqrt((M.values ** 2).sum(0) + 1e-12)
        V = Z * w
        best, worst = V.max(0), V.min(0)
        dp = np.sqrt(((V - best) ** 2).sum(1))
        dn = np.sqrt(((V - worst) ** 2).sum(1))
        C = dn / (dp + dn + 1e-12)
        for aid, c in zip(g.index, C):
            topsis.append({"app_id": aid, "segment": seg, "closeness": round(float(c), 4)})
    res["topsis"] = topsis
    res["weights_by_segment"] = seg_weights

    # release-level backtest: baseline before release, signal in first 14 days, outcome 15-42 days
    rel = []
    df["dt"] = pd.to_datetime(df.date, errors="coerce", utc=True)
    for aid, ga in df.groupby("app_id"):
        ga = ga.sort_values("dt")
        for ver, gv in ga[ga.version != ""].groupby("version"):
            start = gv.dt.min()
            if pd.isna(start):
                continue
            dates = ga.dt
            pre = (dates < start) & (dates >= start - pd.Timedelta(days=28))
            sig = (dates >= start) & (dates < start + pd.Timedelta(days=14))
            post = (dates >= start + pd.Timedelta(days=14)) & (dates < start + pd.Timedelta(days=42))
            if pre.sum() < 4 or sig.sum() < 6 or post.sum() < 4:
                continue
            gp, gs, go = ga[pre], ga[sig], ga[post]
            base = gp.rating.mean()
            sev_base = (gp.rating <= 2).mean()
            idx = 0.0
            for d in DIMS:
                m = gs[d] == 1
                idx += res["weights"][d] * ((m.mean() * gs.loc[m, d + "_s"].mean()) if m.any() else 0.0)
            idx += res["weights"]["volume"] * math.log1p(len(gs))
            idx += res["weights"]["rating"] * (5 - gs.rating.mean()) / 4
            rel.append({"app_id": aid, "version": ver, "n": len(gs), "index": idx,
                        "rating_pre": base, "rating_sig": gs.rating.mean(),
                        "rating_post": go.rating.mean(),
                        "severe_pre": sev_base, "severe_post": (go.rating <= 2).mean(),
                        "decline": base - go.rating.mean()})
    rd = pd.DataFrame(rel)
    if len(rd) > 10:
        # decision target: the release stays in a critical state after the signal window
        rd["critical"] = ((rd.rating_post <= 2.5) | (rd.severe_post >= 0.6)).astype(int)
        base_rate = round(float(rd.critical.mean()), 3)
        rows = []
        for B in (5, 10, 20):
            def pat(score):
                top = rd.assign(s=score).nlargest(B, "s")
                return round(float(top.critical.mean()), 3), round(float(top.critical.sum() / max(1, rd.critical.sum())), 3)
            rows.append({"B": B, "base": base_rate,
                         "index_P": pat(rd["index"])[0], "index_R": pat(rd["index"])[1],
                         "volume_P": pat(rd["n"])[0], "volume_R": pat(rd["n"])[1],
                         "lowrating_P": pat(-rd["rating_pre"])[0], "lowrating_R": pat(-rd["rating_pre"])[1],
                         "decline_P": pat(rd["rating_pre"] - rd["rating_sig"])[0],
                         "decline_R": pat(rd["rating_pre"] - rd["rating_sig"])[1]})
        res["backtest"] = {"releases": int(len(rd)),
                           "critical": int(rd.critical.sum()), "base_rate": base_rate,
                           "spearman_index_post": round(float(stats.spearmanr(rd["index"], rd["rating_post"]).correlation), 3),
                           "spearman_index_decline": round(float(stats.spearmanr(rd["index"], rd["decline"]).correlation), 3),
                           "spearman_pre_post": round(float(stats.spearmanr(rd["rating_pre"], rd["rating_post"]).correlation), 3),
                           "mean_decline_critical": round(float(rd.loc[rd.critical == 1, "decline"].mean()), 3),
                           "mean_decline_other": round(float(rd.loc[rd.critical == 0, "decline"].mean()), 3),
                           "by_B": rows}
    else:
        res["backtest"] = {"releases": int(len(rd)), "note": "too few releases"}

    # storefront comparison in 2026
    d26 = df[df.date.str[:4] == "2026"]
    cn, us = d26[d26.storefront == "cn"], d26[d26.storefront == "us"]
    comp = {"n_cn": int(len(cn)), "n_us": int(len(us)),
            "rating_cn": round(cn.rating.mean(), 3), "rating_us": round(us.rating.mean(), 3),
            "mw_p": float(stats.mannwhitneyu(cn.rating, us.rating).pvalue),
            "severe_cn": round((cn.rating <= 2).mean(), 3), "severe_us": round((us.rating <= 2).mean(), 3),
            "dims": {}}
    for d in DIMS:
        a, b = (cn.rating <= 2) & (cn[d] == 1), (us.rating <= 2) & (us[d] == 1)
        comp["dims"][d] = {"cn": round(a.sum() / max(1, (cn.rating <= 2).sum()), 3),
                           "us": round(b.sum() / max(1, (us.rating <= 2).sum()), 3),
                           "p": float(stats.fisher_exact([[a.sum(), (cn.rating <= 2).sum() - a.sum()],
                                                          [b.sum(), (us.rating <= 2).sum() - b.sum()]])[1])}
    res["storefront_2026"] = comp

    json.dump(res, open(f"{OUT}/results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("corpus", "weights", "ahp", "backtest")},
                     ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
