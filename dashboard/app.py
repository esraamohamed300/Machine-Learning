"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (simulated, EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
v = res.get("validation", {})
rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")} for k, m in v.items() if isinstance(m, dict) and "auc" in m]
left, right = st.columns([3, 2])
with left:
    st.caption("Time-based validation on trips (last 20% by request time); Recall@15% = share of real failures in the top 15% by risk")
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("model").round(3), use_container_width=True)
    st.caption(f"Deployed: gradient-boosted trees (HGB), refitted on trips + recent. NN decision: {res.get('nn_decision', '?')}. "
               f"Recent-period Recall@15%: {res.get('investigation', {}).get('recall_before_fix', 0):.2f} before the est_fare unit repair, "
               f"{res.get('investigation', {}).get('recall_after_fix', 0):.2f} after.")
with right:
    if len(dec):
        counts, edges = np.histogram(dec.p_fail, bins=np.linspace(0, 1, 11))
        st.caption(f"Predicted failure risk of the {len(dec):,} holdout requests (mean p_fail {dec.p_fail.mean():.2f})")
        st.bar_chart(pd.DataFrame({"requests": counts}, index=[f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:])]))

st.header("2. Requests to act on first")
st.caption("Highest estimated benefit first (simulated EGP); every other request gets NO_ACTION")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15).round(3), use_container_width=True)

st.header("3. Recommended actions and budget")
c1, c2 = st.columns(2)
c1.bar_chart(dec.action.value_counts())
eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
c2.caption("Policy comparison on the public holdout - estimated benefit (simulated, EGP)")
if eb:
    c2.dataframe(pd.DataFrame([eb]).T.rename(columns={0: "estimated benefit (simulated EGP)"}))
else:
    c2.info("no baselines")
st.caption(f"Capacity used: {summ.get('n_actions', 0)} of {summ.get('capacity', 0)} action slots (15% of requests); "
           f"budget used: {summ.get('total_cost', 0):,.0f} of {summ.get('budget', 0):,.0f} EGP (3 EGP per request).")

st.header("4. Customer segments")
seg = pd.read_csv(rd("segments.csv")) if os.path.exists(rd("segments.csv")) else pd.DataFrame(columns=["customer_id", "cluster"])
interp = res.get("segment_interpretations", {})
tab = pd.DataFrame({"customers": seg.cluster.value_counts().sort_index()})
tab["share"] = (tab.customers / tab.customers.sum()).round(3)
tab["profile"] = [interp.get(str(c), "") for c in tab.index]
sa = res.get("decision", {}).get("segments_analysis", {})
st.dataframe(tab, use_container_width=True)
st.caption(f"Do segments help the decisions? Validation on recent requests: {sa.get('claim', '?')} "
           f"({sa.get('difference', 0):+,.0f} EGP simulated, std {sa.get('difference_std', 0):,.0f}). Segments describe customers; the policy does not use them.")

st.header("5. Recommendation")
worst = res.get("decision", {}).get("error_by_group", {}).get("worst_group", "?")
st.success(f"Run the proposed budget-priced policy daily: on this batch it acts on {summ.get('n_actions', 0)} requests for "
           f"{summ.get('total_cost', 0):,.0f} EGP with an estimated benefit of {summ.get('est_benefit_total', 0):,.0f} EGP (simulated), "
           f"{eb.get('proposed', 0) / max(eb.get('top_risk_contact', 1), 1):.1f}x the contact-the-riskiest baseline. "
           f"Prioritise night-time riders (highest failure rate) and review {worst} pickups, where the model misses the most failures. "
           "Keep checking the est_fare unit: a silent unit change dropped recall from 0.68 to 0.14.")
