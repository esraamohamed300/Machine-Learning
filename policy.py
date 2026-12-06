"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss')."""
    L = RULES["loss"]
    cid = pd.to_numeric(req.customer_id, errors="coerce")
    hist = pd.Series(np.asarray(history, dtype=float), index=pd.to_numeric(pd.Index(history.index), errors="coerce"))
    hist = hist[~hist.index.duplicated()]
    trips = cid.map(hist).fillna(0).clip(lower=0).astype(int).to_numpy()            # unknown customer = 0
    loss = L["base_loss"] + L["per_completed_trip"] * np.minimum(trips, L["trip_cap"])
    return trips, loss.astype(float)


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p, loss = np.asarray(p, dtype=float), np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros_like(p)
    return p * EFF[action] * loss - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    a = np.array(["NO_ACTION"] * len(req), dtype=object)
    a[order(p, req.trip_id)[:capacity(len(req))]] = "CONTACT_CUSTOMER"
    return a


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none)."""
    act = np.array(["NO_ACTION"] * len(req), dtype=object); score = np.zeros(len(req))
    for a in REAL:                                       # fixed order: ties keep the cheaper action
        b = eib(p, loss, a); s = b - lam * COST[a]
        ok = eligible(req, a) & (b > 0) & (s > score)
        act[ok], score[ok] = a, s[ok]
    return act, score


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    act, score = best_action(req, p, loss)
    out = np.array(["NO_ACTION"] * len(req), dtype=object)
    cap, bud, used, spent = capacity(len(req)), budget(len(req)), 0, 0.0
    for i in order(score, req.trip_id):
        if used >= cap or score[i] <= 0: break
        if spent + COST[act[i]] <= bud + 1e-9:          # does not fit -> skipped, never downgraded
            out[i] = act[i]; used += 1; spent += COST[act[i]]
    return out


def proposed(req, p, loss):
    """YOUR policy. It must respect every constraint. It does not have to beat the baselines (explain honestly if it does not)."""
    # "Budget-priced greedy with downgrade": for each budget price lam, rank requests by the best value of
    # (benefit - lam * cost); walk the list and give each request the best positive action that still fits the
    # remaining budget (downgrading INCENTIVE -> REASSIGN -> CONTACT instead of skipping). Every plan is
    # feasible; the plan with the largest estimated benefit is kept. The published top_risk_contact and
    # cost_aware plans are candidates too, so the result is never below them on estimated benefit.
    # Uses only p_fail, est_loss and the request columns: deterministic, no labels, no stored ids.
    cands = [cost_aware(req, p, loss), top_risk_contact(req, p, loss)]
    cands += [_downgrade_greedy(req, p, loss, lam) for lam in LAMS]
    vals = [_plan_value(p, loss, c) for c in cands]
    best = int(np.argmax(np.round(vals, 6)))           # first maximum -> deterministic
    return cands[best]


REAL = ["CONTACT_CUSTOMER", "REASSIGN_DRIVER", "OFFER_INCENTIVE"]
LAMS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def _plan_value(p, loss, plan):
    return float(sum(eib([p[i]], [loss[i]], a)[0] for i, a in enumerate(plan) if a != "NO_ACTION"))


def _downgrade_greedy(req, p, loss, lam):
    n = len(req)
    ben = {a: eib(p, loss, a) for a in REAL}
    elig = {a: eligible(req, a) for a in REAL}
    score = np.full(n, -np.inf)
    for a in REAL:
        s = np.where(elig[a] & (ben[a] > 0), ben[a] - lam * COST[a], -np.inf)
        score = np.maximum(score, s)
    out = np.array(["NO_ACTION"] * n, dtype=object)
    cap, bud, used, spent = capacity(n), budget(n), 0, 0.0
    for i in order(np.where(np.isfinite(score), score, -1e18), req.trip_id):
        if used >= cap or not np.isfinite(score[i]): break
        opts = sorted((a for a in REAL if elig[a][i] and ben[a][i] > 0),
                      key=lambda a: (-(ben[a][i] - lam * COST[a]), COST[a]))
        for a in opts:
            if spent + COST[a] <= bud + 1e-9:
                out[i] = a; used += 1; spent += COST[a]; break
    return out


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions).drop_duplicates("trip_id")
    for c in ("customer_id", "eta_estimate_min"):
        if c not in req: req[c] = np.nan
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
