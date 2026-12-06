# CairoGo – Machine Learning Project (Team T_20230046, pack v21)

**Repository (private, team members only):** https://github.com/esraamohamed300/Machine-Learning.git

## Team Contributions

| Team member | Role | Work |
| --- | --- | --- |
| Ahmed | Data audit and preparation | Tasks 1–2: zone-name join repair, `est_fare` unit shift, leakage columns, confounding, missingness |
| Abdulrhman | Models and prediction | Tasks 3, 3b: model comparison, final model, `holdout_predictions.csv`, saved model |
| Eyad | Customer analysis and research | Tasks 4–5: K-means segments, Local-k experiment |
| Esraa | Recent data and NLP | Tasks 6–7: recent-period diagnosis and repair (also inside `predict.py`), Naive Bayes vs SVM on reviews |
| Adham | Decisions and application | Part 2 (`policy.py`, baselines, segment test) and Part 3 (FastAPI, Docker, dashboard) |

## 1. Project Overview

CairoGo is a machine learning project designed to predict the probability of trip failure and support operational decision-making.

The project uses historical customer and trip information to train a classification model. The resulting predictions are used by a decision policy to help identify trips that may require intervention.

The project also provides a prediction API and an interactive dashboard.

The pipeline is: **clean and audit the data → predict `p_fail` → rank requests → choose actions → serve it through an API and a dashboard.**

## 2. Final Prediction Model

After comparing multiple machine learning algorithms, the team selected **HistGradientBoostingClassifier (HGB)** as the final model.

The model was selected based on its overall predictive performance.

### Model comparison (time-based split: earliest 80% of trips for training, latest 20% for validation)

| Model | ROC-AUC | Recall@15% |
| --- | ---: | ---: |
| **HistGradientBoosting (final)** | **0.948** | **0.641** |
| MLP (64-32, early stopping) | 0.910 | 0.584 |
| Local-k | 0.884 | 0.546 |
| kNN (k = 101, scaled) | 0.844 | 0.469 |
| Logistic Regression | 0.844 | 0.426 |

The best possible Recall@15% on this validation set is 0.678, because only 15% of requests can be flagged.

- The neural network was **not deployed**: it is not clearly better than HGB.
- Local-k showed **no significant difference** from the best fixed k over 6 forward-in-time resamples.
- **Recent period:** on `recent_labelled`, Recall@15% was 0.14 before the `est_fare` unit repair and 0.68 after it.

## 3. Decision Policy

`policy.py` implements the published rules: `est_benefit = p_fail × effectiveness × est_loss − cost`, with `est_loss = 50 + 10 × min(completed trips, 15)`. At most ⌊15% of the batch⌋ requests get an action, total cost is at most 3 EGP per request, and `REASSIGN_DRIVER` is only used when `eta_estimate_min` is known and above 5.

The final policy, `budget_priced_greedy_with_downgrade`, chooses the best of the published cost-aware and top-risk plans and several budget-priced greedy plans, so its estimated benefit is never below the baselines.

Result on the public holdout (3,059 requests; capacity 458; budget 9,177 EGP) — **all money figures are simulated estimates, not observed profit**:

| Plan | Estimated benefit (EGP) |
| --- | ---: |
| No action | 0 |
| Contact the riskiest 15% | 4,042 |
| Cost-aware baseline | 9,911 |
| **Proposed policy** | **10,322** (458 actions, cost 8,595 EGP) |

Customer segments (K-means, k = 3) did **not** improve decisions (−362 EGP simulated, std 180), so the policy does not use them.

## 4. Recommendation

Run the proposed policy on each batch of requests: it spends the budget on the requests with the highest estimated benefit and uses about 2.6× the estimated benefit of simply contacting the riskiest 15%. Monitor the `est_fare` unit and the failure rate over time, because a silent unit change dropped recall from 0.68 to 0.14. Review **midtown** pickups separately: the model misses almost all failures there (miss rate 1.0 on validation), and a midtown-only model also performs poorly, so these failures are hard to predict from request-time data.

## 5. Project Structure

- `predict.py` – scores requests: `python predict.py --input in.csv --output out.csv`
- `model.joblib` – saved model with small zone/driver/customer lookup tables
- `features.py` – repairs and feature engineering (shared by training and `predict.py`)
- `policy.py` – decision policy: `python policy.py --input in.csv --predictions out.csv --output decisions.csv`
- `DECISION_RULES.json` – published decision rules
- `build_history.py`, `customer_history.csv` – completed trips per customer
- `holdout_predictions.csv`, `decisions.csv` – outputs on the public holdout
- `segments.csv` – customer segments
- `results.json` – all audit, validation and decision results
- `team_analysis.ipynb`, `team_tasks.py`, `metrics.py`, `localk.py` – analysis code and evidence
- `team.csv` – team member IDs (leader first)
- `service/` – FastAPI app and Docker setup (see `service/README_SERVICE.md`)
- `dashboard/` – Streamlit dashboard, `summary.json`, `dashboard.png`

## 6. Running the Prediction Script

Install the packages pinned in `service/requirements.txt`, then run:

```bash
python predict.py --input <path_to>/holdout_inputs.csv --output my_test_predictions.csv
```

The output has the columns `trip_id,p_fail`, one row per request. To get decisions for the same requests:

```bash
python policy.py --input <path_to>/holdout_inputs.csv --predictions my_test_predictions.csv --output my_decisions.csv
```

## 7. API Service and Docker

A FastAPI service exposes `GET /health`, `POST /predict` and `POST /decide`. Full instructions, request formats and Docker commands are in `service/README_SERVICE.md`.

```bash
python -m uvicorn service.app:app --reload
docker build -f service/Dockerfile -t cairogo-api .
docker run -d --name cairogo-container -p 8000:8000 cairogo-api
```

## 8. Dashboard

```bash
python -m streamlit run dashboard/app.py
```

It shows the risk summary and model comparison, the requests to act on first, actions against budget and capacity, the estimated benefit (labelled as simulated), and the customer segments with a business recommendation.



## 9. Notes

- The selected final model is HistGradientBoostingClassifier.
- The project includes a trained model, prediction pipeline, decision policy, API, and dashboard.
- The API was tested successfully locally and through Docker.
- The Docker health endpoint and prediction endpoint returned successful responses.
- All money figures are simulated estimates under the published assumptions, not observed real-world profit.
