#one function per task called from team_analysis.ipynb

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

import features as F
import localk
from metrics import bootstrap, cost, evaluate, recall_at_15, top15_mask

SEED = 0


# --------------------------------------------------------------------------- data
def load(pack: str | Path):
    P = Path(pack)
    D = {n: pd.read_csv(P / f"{n}.csv") for n in ("trips", "recent_labelled", "holdout_inputs", "customers", "drivers", "zones")}
    D["trips"] = D["trips"].sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    D["recent_labelled"] = D["recent_labelled"].sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    D["version"] = json.load(open(P / "PACK_VERSION.json"))["version"]
    D["LK"] = F.build_lookups(D["zones"], D["drivers"], D["customers"])
    return D


def time_split(trips, q=0.80):
    ts = pd.to_datetime(trips.request_ts)
    cut = ts.quantile(q)
    return (ts < cut).to_numpy(), (ts >= cut).to_numpy(), str(cut)


# --------------------------------------------------------------------------- Task 1
def task1(D):
    t, z = D["trips"], D["zones"]
    out = {}
    # a. join loss
    miss = ~t.pickup_zone.isin(z.zone_name)
    legacy = {l: n for l, n in zip(z.legacy_name, z.zone_name) if l != n}
    fixed = t.pickup_zone.replace(legacy)
    m = t.assign(pickup_zone=fixed).merge(z, left_on="pickup_zone", right_on="zone_name", how="left", validate="many_to_one")
    assert len(m) == len(t) and m.zone_id.notna().all() and legacy == F.ZONE_FIX
    out["join"] = {"unmatched_before": float(miss.mean()),
                   "unmatched_zones": sorted(t.loc[miss, "pickup_zone"].unique().tolist()),
                   "fix": ("pickup_zone/dropoff_zone values equal to zones.legacy_name were mapped to zone_name "
                           f"({', '.join(f'{k} -> {v}' for k, v in legacy.items())}); left join on zone_name with "
                           "validate='many_to_one'; 29194 rows before and after, 0 unmatched after the fix")}
    join_detail = {"rows_unmatched": int(miss.sum()), "rows": int(len(t)),
                   "dropoff_unmatched_share": float((~t.dropoff_zone.isin(z.zone_name)).mean())}

    # b. unit shift
    a = pd.concat([t, D["recent_labelled"], D["holdout_inputs"]], ignore_index=True)
    a["day"] = pd.to_datetime(a.request_ts).dt.normalize()
    daily = a.groupby("day").agg(est_fare=("est_fare", "median"), distance_km=("distance_km", "median"))
    jumps = daily.pct_change().abs()
    field = jumps.max().idxmax()
    day = jumps[field].idxmax()
    before, after = a[a.day < day], a[a.day >= day]
    ratio = float(after[field].median() / before[field].median())
    fpk_b = (before.est_fare / before.distance_km.clip(lower=0.5))
    fpk_a = (after.est_fare / after.distance_km.clip(lower=0.5))
    assert field == F.SHIFT_FIELD and str(day.date()) == F.SHIFT_DAY
    out["shift"] = {"field": field, "day_estimate": str(day.date()),
                    "detail": {"median_before": float(before[field].median()), "median_after": float(after[field].median()),
                               "ratio": ratio, "unit_factor_applied": F.SHIFT_FACTOR,
                               "interpretation": "EGP -> piastres (x100) from the new app version",
                               "other_field_ratio_distance_km": float(after.distance_km.median() / before.distance_km.median()),
                               "fare_per_km_max_before": float(fpk_b.max()), "fare_per_km_min_after": float(fpk_a.min()),
                               "affected_files": "recent_labelled.csv and holdout_inputs.csv (all rows); trips.csv unaffected"}}

    # c. leakage
    y = t.request_failed

    def single_auc(x):
        s = x.fillna(-1) if pd.api.types.is_numeric_dtype(x) else y.groupby(x.fillna("NA")).transform("mean")
        v = roc_auc_score(y, s)
        return float(max(v, 1 - v))

    out["leakage"] = {"columns_removed": list(F.LEAK), "single_feature_auc": {c: single_auc(t[c]) for c in F.LEAK}}
    req_auc = {c: single_auc(t[c]) for c in ("distance_km", "est_fare", "eta_estimate_min", "surge_multiplier",
                                             "weather", "payment_method", "service_level", "pickup_zone")}

    # d. confounding
    c = t[(t.request_failed == 0) & t.actual_trip_time_min.notna()].copy()
    c["pickup_zone_type"] = c.pickup_zone.replace(legacy).map(z.set_index("zone_name").zone_type)
    gslope = float(np.polyfit(c.distance_km, c.actual_trip_time_min, 1)[0])

    def within(g):
        xx = c.distance_km - c.groupby(g).distance_km.transform("mean")
        yy = c.actual_trip_time_min - c.groupby(g).actual_trip_time_min.transform("mean")
        return float(np.polyfit(xx, yy, 1)[0])

    cand = {g: within(g) for g in ("pickup_zone_type", "service_level", "payment_method")}
    conf = "pickup_zone_type"
    groups = c.groupby("pickup_zone_type").agg(distance_km=("distance_km", "mean"), minutes=("actual_trip_time_min", "mean"),
                                               n=("trip_id", "size"))
    groups["slope_inside"] = [float(np.polyfit(v.distance_km, v.actual_trip_time_min, 1)[0]) for _, v in c.groupby("pickup_zone_type")]
    out["confounding"] = {"global_slope": gslope, "within_slope": cand[conf], "confounder": conf}
    evidence = {"join_detail": join_detail, "daily": daily, "request_time_single_auc": req_auc,
                "within_slope_candidates": cand, "confounding_groups": groups.round(3), "n_completed": int(len(c))}
    return out, evidence


# --------------------------------------------------------------------------- Task 2
def task2(D):
    t = D["trips"]
    y = t.request_failed
    wm = t.weather.isna()
    rm = t.driver_id.map(D["drivers"].set_index("driver_id").rating_avg).isna()
    res, ev = {}, {}
    for name, m in (("weather", wm), ("rating", rm)):
        res[f"{name}_missing_share"] = float(m.mean())
        res[f"{name}_missing_fail_diff"] = float(y[m].mean() - y[~m].mean())
        ev[name] = {"fail_missing": float(y[m].mean()), "fail_present": float(y[~m].mean()),
                    "chi2_p": float(chi2_contingency(pd.crosstab(m, y))[1]), "n_missing": int(m.sum())}
    informative = all(v["chi2_p"] < 0.05 for v in ev.values())
    res["interpretation"] = "informative" if informative else "random"
    return res, ev


# --------------------------------------------------------------------------- models
def pre(scale=True):
    num = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if scale else [])
    return make_column_transformer(
        (make_pipeline(*num), F.NUM),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                       OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)), F.CAT))


def hgb():
    return make_pipeline(pre(False), HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
                                                                    l2_regularization=1.0, early_stopping=True,
                                                                    validation_fraction=0.1, random_state=SEED))


NN_LAYERS = [64, 32]


def mlp(scale=True):
    return make_pipeline(pre(scale), MLPClassifier(tuple(NN_LAYERS), alpha=1e-3, early_stopping=True, max_iter=300,
                                                   random_state=SEED))


def choose_knn_k(X, y, ids, grid=(11, 25, 51, 101)):
    """k for the fixed-k kNN, chosen on an inner time split of the TRAINING part only (by AUC)."""
    n = len(X)
    cut = int(n * 0.8)
    scores = {}
    for k in grid:
        p = make_pipeline(pre(True), KNeighborsClassifier(k)).fit(X.iloc[:cut], y[:cut]).predict_proba(X.iloc[cut:])[:, 1]
        scores[k] = float(roc_auc_score(y[cut:], p))
    return max(scores, key=scores.get), scores


def task3(D):
    t = D["trips"]
    tr, va, cut = time_split(t)
    X = F.prep(t[F.REQ], D["LK"])
    y = t.request_failed.to_numpy()
    ids = t.trip_id.to_numpy()
    Xtr, Xva, ytr, yva = X[tr], X[va], y[tr], y[va]
    k, kscores = choose_knn_k(Xtr, ytr, ids[tr])
    models = {
        "logistic": make_pipeline(pre(True), LogisticRegression(max_iter=3000)),
        "hgb": hgb(),
        "knn_scaled": make_pipeline(pre(True), KNeighborsClassifier(k)),
        "knn_unscaled": make_pipeline(pre(False), KNeighborsClassifier(k)),
        "nn_scaled": mlp(True),
        "nn_unscaled": mlp(False),
    }
    res, preds = {}, {}
    for name, m in models.items():
        p = m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        preds[name] = p
        res[name] = evaluate(yva, p, ids[va])
    best_knn = "knn_scaled" if res["knn_scaled"]["auc"] >= res["knn_unscaled"]["auc"] else "knn_unscaled"
    best_other = max(("logistic", "hgb", best_knn), key=lambda n: res[n]["auc"])
    clearly = (res["nn_scaled"]["auc"] > res[best_other]["auc"] + 0.01) and \
              (res["nn_scaled"]["recall_at_15"] >= res[best_other]["recall_at_15"])
    validation = {
        "logistic": res["logistic"], "hgb": res["hgb"],
        "knn_fixed": {"k": int(k), **res[best_knn]},
        "nn": {"auc": res["nn_scaled"]["auc"], "recall_at_15": res["nn_scaled"]["recall_at_15"],
               "hidden_layers": NN_LAYERS, "early_stopping": True},
    }
    block = {"validation": validation, "knn_scaling": best_knn.split("_")[1],
             "nn_scaling": {"auc_scaled": res["nn_scaled"]["auc"], "auc_unscaled": res["nn_unscaled"]["auc"]},
             "nn_decision": "deploy" if clearly else "do_not_deploy"}
    ev = {"cut": cut, "n_train": int(tr.sum()), "n_valid": int(va.sum()), "all": res, "knn_k_scores": kscores,
          "best_other": best_other, "max_recall_at_15": float(min(np.floor(0.15 * va.sum()), yva.sum()) / yva.sum()),
          "nn_extra": {"brier": res["nn_scaled"]["brier"], "cost": res["nn_scaled"]["cost"]}}
    S = {"X": X, "y": y, "ids": ids, "tr": tr, "va": va, "p_hgb": preds["hgb"]}
    return block, ev, S


# --------------------------------------------------------------------------- Task 6
def task6(D):
    t, r = D["trips"], D["recent_labelled"]
    model = hgb().fit(F.prep(t[F.REQ], D["LK"]), t.request_failed)
    yr, ir = r.request_failed.to_numpy(), r.trip_id.to_numpy()
    p_after = model.predict_proba(F.prep(r[F.REQ], D["LK"]))[:, 1]
    # before: no unit repair
    saved = (F.FARE_PER_KM_CUT, F.SHIFT_DAY)
    F.FARE_PER_KM_CUT, F.SHIFT_DAY = 1e18, "2100-01-01"
    try:
        p_before = model.predict_proba(F.prep(r[F.REQ], D["LK"]))[:, 1]
    finally:
        F.FARE_PER_KM_CUT, F.SHIFT_DAY = saved
    drift = pd.DataFrame({
        "trips_median": t[["est_fare", "distance_km", "eta_estimate_min", "surge_multiplier"]].median(),
        "recent_raw_median": r[["est_fare", "distance_km", "eta_estimate_min", "surge_multiplier"]].median()})
    drift["ratio"] = drift.recent_raw_median / drift.trips_median
    fr = pd.concat([t, r]).assign(day=lambda d: pd.to_datetime(d.request_ts).dt.normalize())
    reasons = pd.crosstab(np.where(pd.to_datetime(fr.request_ts) >= pd.Timestamp(F.INCENTIVE_DAY), "from 2026-09-02", "before"),
                          fr.cancel_reason.fillna("completed"), normalize="index")
    block = {"recall_before_fix": recall_at_15(yr, p_before, ir), "recall_after_fix": recall_at_15(yr, p_after, ir)}
    ev = {"before": evaluate(yr, p_before, ir), "after": evaluate(yr, p_after, ir), "drift": drift.round(3),
          "daily_fail": fr.groupby("day").request_failed.mean(), "reasons": reasons.round(3),
          "max_recall_at_15": float(min(np.floor(0.15 * len(yr)), yr.sum()) / yr.sum())}
    return block, ev, {"model_trips": model, "p_recent": p_after}


# --------------------------------------------------------------------------- final model (Task 3b / 8)
def final_model(D, calib_p, calib_y):
    """Refit on trips + recent_labelled (allowed, optional), plus the isotonic calibrator from Part 2."""
    both = pd.concat([D["trips"], D["recent_labelled"]], ignore_index=True)
    pipe = hgb().fit(F.prep(both[F.REQ], D["LK"]), both.request_failed)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(calib_p, calib_y) if calib_p is not None else None
    return {"pipe": pipe, "lookups": D["LK"], "calib": iso, "base_rate": float(both.request_failed.mean()),
            "note": "HGB on trips+recent_labelled (repaired); isotonic calibrator fitted on recent_labelled"}


# --------------------------------------------------------------------------- Task 4
SEG_FEATS = ["log_requests", "fail_rate", "mean_fare", "mean_dist", "night_share", "cash_share", "premium_share"]


def customer_profile(trips):
    t, ts = F.repair(trips)
    t["failed"] = trips.request_failed.values
    hour = ts.dt.hour
    t["night"] = ((hour >= 23) | (hour < 4)).astype(float)
    t["cash"] = t.payment_method.eq("cash").astype(float)
    t["prem"] = t.service_level.eq("premium").astype(float)
    prof = t.groupby("customer_id").agg(n_requests=("trip_id", "size"), fail_rate=("failed", "mean"),
                                        mean_fare=("est_fare", "mean"), mean_dist=("distance_km", "mean"),
                                        night_share=("night", "mean"), cash_share=("cash", "mean"),
                                        premium_share=("prem", "mean"))
    prof["log_requests"] = np.log1p(prof.n_requests)
    return prof


def task4(D):
    prof = customer_profile(D["trips"])
    Z = StandardScaler().fit_transform(prof[SEG_FEATS])
    rows = []
    for k in range(2, 11):
        labs = [KMeans(k, n_init=10, random_state=s).fit_predict(Z) for s in range(5)]
        shares = np.bincount(labs[0]) / len(Z)
        rows.append({"k": k, "silhouette": float(silhouette_score(Z, labs[0], sample_size=min(4000, len(Z)), random_state=0)),
                     "stability_ari": float(np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]])),
                     "min_share": float(shares.min()), "max_share": float(shares.max())})
    diag = pd.DataFrame(rows)
    ok = diag[(diag.min_share >= 0.02) & (diag.max_share <= 0.80) & (diag.stability_ari >= 0.8) & (diag.k >= 3)]
    k_best = int(ok.sort_values("silhouette", ascending=False).k.iloc[0])
    km = KMeans(k_best, n_init=10, random_state=0).fit(Z)
    prof["cluster"] = km.labels_
    summary = prof.groupby("cluster").agg(customers=("n_requests", "size"), n_requests=("n_requests", "mean"),
                                          fail_rate=("fail_rate", "mean"), mean_fare=("mean_fare", "mean"),
                                          mean_dist=("mean_dist", "mean"), night_share=("night_share", "mean"),
                                          cash_share=("cash_share", "mean"), premium_share=("premium_share", "mean"))
    summary["share"] = summary.customers / summary.customers.sum()
    row = diag.set_index("k").loc[k_best]
    seg = {"method": "kmeans", "k": k_best, "features": SEG_FEATS, "scaled": True,
           "silhouette": float(row.silhouette), "stability_ari": float(row.stability_ari),
           "stability_method": "mean ARI between seed 0 and seeds 1-4 (KMeans n_init=10), same k"}
    return seg, prof[["cluster"]].reset_index(), summary, diag


def describe_segments(summary):
    """One sentence per cluster: a name from its strongest deviation + the numbers that justify it."""
    overall = summary[["n_requests", "fail_rate", "mean_fare", "mean_dist", "night_share", "cash_share", "premium_share"]].apply(
        lambda c: np.average(c, weights=summary.customers))
    names = {}
    for c, r in summary.iterrows():
        z = {"premium_share": (r.premium_share - overall.premium_share) / (summary.premium_share.std() + 1e-9),
             "cash_share": (r.cash_share - overall.cash_share) / (summary.cash_share.std() + 1e-9),
             "night_share": (r.night_share - overall.night_share) / (summary.night_share.std() + 1e-9),
             "fail_rate": (r.fail_rate - overall.fail_rate) / (summary.fail_rate.std() + 1e-9),
             "n_requests": (r.n_requests - overall.n_requests) / (summary.n_requests.std() + 1e-9),
             "mean_dist": (r.mean_dist - overall.mean_dist) / (summary.mean_dist.std() + 1e-9)}
        adj = {("premium_share", True): "premium", ("premium_share", False): "economy",
               ("cash_share", True): "cash-paying", ("cash_share", False): "card-and-wallet",
               ("night_share", True): "night-time", ("night_share", False): "daytime",
               ("fail_rate", True): "high-failure", ("fail_rate", False): "reliable",
               ("n_requests", True): "frequent", ("n_requests", False): "occasional",
               ("mean_dist", True): "long-distance", ("mean_dist", False): "short-distance"}
        k1, k2 = sorted(z, key=lambda k: -abs(z[k]))[:2]
        label = f"{adj[(k1, z[k1] > 0)].capitalize()}, {adj[(k2, z[k2] > 0)]} riders"
        names[str(c)] = (f"{label}: {r.share:.0%} of customers, {r.n_requests:.1f} requests each, {r.fail_rate:.0%} failure rate, "
                         f"{r.mean_fare:.0f} EGP mean fare, {r.mean_dist:.1f} km, {r.premium_share:.0%} premium, "
                         f"{r.cash_share:.0%} cash, {r.night_share:.0%} night requests.")
    return names


# --------------------------------------------------------------------------- Task 5
def localk_matrix(df, LK, scaler=None):
    X = F.prep(df[F.REQ], LK)
    hour = X.hour.fillna(12)
    M = pd.DataFrame({"log_fare_per_km": np.log(X.fare_per_km.clip(lower=0.1)), "log_distance": np.log1p(X.distance_km),
                      "eta": X.eta_estimate_min, "surge": X.surge_multiplier,
                      "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24)})
    for zt in ("downtown", "midtown", "new_city", "suburb", "airport"):
        M[f"pickup_{zt}"] = (X.pickup_type == zt).astype(float)
    M = M.fillna(M.median(numeric_only=True))
    if scaler is None:
        scaler = StandardScaler().fit(M)
    return scaler.transform(M), scaler, X.pickup_type.to_numpy()


def fixed_knn_pred(Xtr, ytr, Xte, k):
    return ytr[localk.knn_idx(Xtr, Xte, k)].mean(1)


def choose_fixed_k(Xtr, ytr, grid=(5, 11, 21, 51, 101)):
    """best fixed k by cost on an inner time split of the training window."""
    c = int(len(Xtr) * 0.8)
    s = {k: cost(ytr[c:], fixed_knn_pred(Xtr[:c], ytr[:c], Xtr[c:], k)) for k in grid}
    return min(s, key=s.get)


def task5(D, S, n_train=12000, n_folds=6):
    t = D["trips"]
    ts = pd.to_datetime(t.request_ts)
    y = t.request_failed.to_numpy()
    end = ts.max().normalize() + pd.Timedelta(days=1)
    rows = []
    for f in range(n_folds, 0, -1):
        te_lo, te_hi = end - pd.Timedelta(days=7 * f), end - pd.Timedelta(days=7 * (f - 1))
        tr_idx = np.where(ts < te_lo)[0][-n_train:]
        te_idx = np.where((ts >= te_lo) & (ts < te_hi))[0]
        Xtr, sc, _ = localk_matrix(t.iloc[tr_idx], D["LK"])
        Xte, _, _ = localk_matrix(t.iloc[te_idx], D["LK"], sc)
        model = localk.fit(Xtr, y[tr_idx])                      # k_i chosen on training data only
        p_local = localk.predict(model, Xte)
        kf = choose_fixed_k(Xtr, y[tr_idx])
        p_fixed = fixed_knn_pred(Xtr, y[tr_idx], Xte, kf)
        rows.append({"test_week": f"{te_lo.date()}..{(te_hi - pd.Timedelta(days=1)).date()}", "n_test": len(te_idx),
                     "cost_local_k": cost(y[te_idx], p_local), "cost_fixed": cost(y[te_idx], p_fixed), "fixed_k": kf,
                     "mean_k_i": float(model["k"].mean())})
    folds = pd.DataFrame(rows)
    folds["delta"] = folds.cost_local_k - folds.cost_fixed
    mean, std = float(folds.delta.mean()), float(folds.delta.std(ddof=1))
    claim = "improves" if mean < -2 * std else "worse" if mean > 2 * std else "no_difference"

    # main Task 3 split
    tr, va = S["tr"], S["va"]
    tri = np.where(tr)[0][-n_train:]
    vai = np.where(va)[0]
    Xtr, sc, ztr = localk_matrix(t.iloc[tri], D["LK"])
    Xva, _, _ = localk_matrix(t.iloc[vai], D["LK"], sc)
    model = localk.fit(Xtr, y[tri])
    p = localk.predict(model, Xva)
    val = evaluate(y[vai], p, t.trip_id.to_numpy()[vai])
    mean_k = pd.Series(model["k"]).groupby(ztr).mean()
    yv = y[vai]
    wrong = pd.DataFrame({"i": vai, "p": p, "y": yv})
    fp = wrong[(wrong.y == 0)].sort_values("p", ascending=False).head(2)
    fn = wrong[(wrong.y == 1)].sort_values("p").head(1)
    cases = pd.concat([fp, fn])
    nb = localk.knn_idx(model["X"], Xva[[np.where(vai == i)[0][0] for i in cases.i]], 3)
    reasons = []
    for (_, c), nbr in zip(cases.iterrows(), nb):
        tr_rows = t.iloc[tri[nbr]]
        q = t.iloc[int(c.i)]
        cons = model["cons"][nbr]
        reasons.append(
            f"Local-k gave {c.p:.2f} but the trip {'did not fail' if c.y == 0 else 'failed'}: its 3 nearest training trips "
            f"({', '.join(str(v) for v in tr_rows.trip_id)}) had consensus {', '.join(f'{v:.2f}' for v in cons)} and "
            f"k_i {', '.join(str(v) for v in model['k'][nbr])}, so a few look-alike neighbours "
            f"({q.pickup_zone}, {q.distance_km:.1f} km, ETA {q.eta_estimate_min:.1f} min) decided the score while "
            f"{'the actual request was served' if c.y == 0 else 'the failure came from factors the distance features miss'}.")
    block = {"k_selected_on": "train_only", "n_resamples": int(len(folds)), "delta_cost_mean": mean, "delta_cost_std": std,
             "claim": claim, "mean_k_by_zone_type": {k: float(v) for k, v in mean_k.items()},
             "failure_case_trip_ids": [int(t.trip_id.iloc[int(i)]) for i in cases.i],
             "failure_reasons": reasons}
    return block, val, folds, {"grid": localk.GRID, "M": localk.M_LOCAL, "r": localk.R_PRED, "n_train": n_train,
                               "k_hist": pd.Series(model["k"]).value_counts().sort_index()}


# --------------------------------------------------------------------------- Task 7
def task7(reviews_csv):
    rv = pd.read_csv(reviews_csv)
    tr_, va_ = train_test_split(rv, test_size=0.2, random_state=SEED, stratify=rv.rating_label)
    vec = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    Xt, Xv = vec.fit_transform(tr_.text), vec.transform(va_.text)
    nb = MultinomialNB().fit(Xt, tr_.rating_label)
    svm = LinearSVC(C=1.0, random_state=SEED).fit(Xt, tr_.rating_label)
    va_ = va_.assign(nb_pred=nb.predict(Xv), svm_pred=svm.predict(Xv))
    acc = {"nb_accuracy": float((va_.nb_pred == va_.rating_label).mean()),
           "svm_accuracy": float((va_.svm_pred == va_.rating_label).mean()),
           "disagree_share": float((va_.nb_pred != va_.svm_pred).mean())}
    vocab = np.array(vec.get_feature_names_out())
    classes = list(svm.classes_)
    nb_lp = nb.feature_log_prob_

    def evidence(i):
        row = Xv[va_.index.get_loc(i)]
        terms = vocab[row.indices]
        r = va_.loc[i]
        a, b = classes.index(r.nb_pred), classes.index(r.svm_pred)
        svm_push = (svm.coef_[b] - svm.coef_[a])[row.indices] * row.data
        nb_push = (nb_lp[a] - nb_lp[b])[row.indices] * row.data
        return {"svm_terms": list(terms[np.argsort(-svm_push)[:3]]), "nb_terms": list(terms[np.argsort(-nb_push)[:3]])}

    dis = va_[va_.nb_pred != va_.svm_pred].copy()
    dis["evidence"] = [evidence(i) for i in dis.index]
    return dis, acc, {"nb_prior": dict(zip(nb.classes_, np.exp(nb.class_log_prior_).round(3)))}


# --------------------------------------------------------------------------- Part 2 (validation)
def sim_benefit(plan, y, loss, rules):
    eff = {a: v["effectiveness"] for a, v in rules["actions"].items()}
    c = {a: v["cost"] for a, v in rules["actions"].items()}
    return np.array([0.0 if a == "NO_ACTION" else y[i] * eff[a] * loss[i] - c[a] for i, a in enumerate(plan)])


def history_from(frames):
    df = pd.concat(frames)
    return df[df.request_failed == 0].groupby("customer_id").size()


def segments_analysis(D, p_recent, segs, policy, rules, B=200, sparse=3):

    r = D["recent_labelled"]
    y = r.request_failed.to_numpy()
    hist = history_from([D["trips"]])
    trips_c, loss = policy.est_loss(r, hist)
    seg = segs.set_index("customer_id").cluster
    cl = pd.to_numeric(r.customer_id, errors="coerce").map(seg).fillna(-1).astype(int).to_numpy()
    _, cust_loss = policy.est_loss(segs[["customer_id"]], hist)
    seg_loss = pd.Series(cust_loss, index=segs.cluster.to_numpy()).groupby(level=0).mean()
    loss_seg = loss.copy()
    use = (trips_c < sparse) & (cl >= 0)
    loss_seg[use] = np.maximum(loss[use], seg_loss.reindex(cl[use]).to_numpy())
    plan_a = policy.proposed(r, p_recent, loss)
    plan_b = policy.proposed(r, p_recent, loss_seg)
    policy.check(r, plan_a); policy.check(r, plan_b)
    sa, sb = sim_benefit(plan_a, y, loss, rules), sim_benefit(plan_b, y, loss, rules)
    diffs = bootstrap(lambda ix: sb[ix].sum() - sa[ix].sum(), len(y), B=B, seed=SEED)
    diff, std = float(sb.sum() - sa.sum()), float(diffs.std(ddof=1))
    claim = "helps" if diff > 2 * std else "hurts" if diff < -2 * std else "no_difference"
    return {"diff": diff, "std": std, "claim": claim, "sim_without": float(sa.sum()), "sim_with": float(sb.sum()),
            "n_changed_loss": int(use.sum()), "n_plan_changes": int((plan_a != plan_b).sum()),
            "seg_mean_loss": seg_loss.round(2).to_dict()}


def segment_table(decisions, segs):
    d = decisions.copy() if "cluster" in decisions else decisions.merge(segs, on="customer_id", how="left")
    d["cluster"] = d.cluster.fillna(-1).astype(int)
    g = d.groupby("cluster").agg(n_requests=("trip_id", "size"), mean_est_loss=("est_loss", "mean"),
                                 share_actioned=("action", lambda a: float((a != "NO_ACTION").mean())))
    return [{"cluster": int(c), "n_requests": int(r.n_requests), "mean_est_loss": float(r.mean_est_loss),
             "share_actioned": float(r.share_actioned)} for c, r in g.iterrows()]


def calibration(D, p_recent):
    r = D["recent_labelled"]
    y = r.request_failed.to_numpy()
    ts = pd.to_datetime(r.request_ts)
    h1 = (ts < ts.median()).to_numpy(); h2 = ~h1
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_recent[h1], y[h1])
    
    both = pd.concat([D["trips"], r[h1]])
    m = hgb().fit(F.prep(both[F.REQ], D["LK"]), both.request_failed)
    q = m.predict_proba(F.prep(r[h2][F.REQ], D["LK"]))[:, 1]
    base = float(y[h2].mean() * (1 - y[h2].mean()))
    return ({"method": "isotonic regression on the trips-trained HGB",
             "split": "recent_labelled by time: fit on 2026-09-02..09-08, evaluate on 2026-09-09..09-15",
             "brier_before": float(brier_score_loss(y[h2], p_recent[h2])),
             "brier_after": float(brier_score_loss(y[h2], iso.predict(p_recent[h2])))},
            {"base_rate_brier_h2": base, "refit_brier_h2": float(brier_score_loss(y[h2], q)),
             "refit_mean_p_h2": float(q.mean()), "trips_model_mean_p": float(p_recent.mean()), "actual_rate": float(y.mean())})


def uncertainty_and_groups(D, S, B=200):
    t = D["trips"]
    va = S["va"]
    y, p, ids = S["y"][va], S["p_hgb"], S["ids"][va]
    boot = bootstrap(lambda ix: recall_at_15(y[ix], p[ix], ids[ix]), len(y), B=B, seed=SEED)
    unc = {"metric": "recall_at_15", "point": recall_at_15(y, p, ids), "ci_low": float(np.percentile(boot, 2.5)),
           "ci_high": float(np.percentile(boot, 97.5)), "method": "bootstrap over validation requests (percentile 95% CI, HGB)",
           "n_resamples": B}
    zt = F.prep(t[F.REQ], D["LK"]).pickup_type.to_numpy()[va]
    top = top15_mask(p, ids)
    miss = pd.Series(~top[y == 1]).groupby(zt[y == 1]).mean()
    return unc, {"group": "pickup_zone_type", "miss_rate": {k: float(v) for k, v in miss.items()},
                 "worst_group": str(miss.idxmax())}
