# CairoGo service

A small FastAPI service that wraps the team's `predict.py` and `policy.py`. It returns exactly the same answers as the scripts, because each request is processed by running them.

## Files

- `app.py` – the FastAPI application (starter contract, unchanged)
- `Dockerfile` – builds the image from the **root of the team submission**
- `requirements.txt` – pinned versions (Python 3.13, fastapi 0.128.2, uvicorn 0.48.0, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3)
- `test_request.py` – quick check of `/health` and `/predict`

The service needs `predict.py`, `model.joblib`, `features.py`, `policy.py`, `DECISION_RULES.json` and `customer_history.csv` at the team root (the folder that contains `service/`). It needs no internet connection.

## Run locally

From the team root (not from inside `service/`):

```bash
pip install -r service/requirements.txt
python -m uvicorn service.app:app --reload
```

The interactive API documentation, where you can try every endpoint, is at `http://localhost:8000/docs`.

Quick test with the provided script (it sends the first 5 rows of a file to `/predict`):

```bash
python service/test_request.py http://127.0.0.1:8000 <path_to>/holdout_inputs.csv
```

## Endpoints

### `GET /health`
Returns `{"status": "ok"}`.

### `POST /predict`
Body: `{"records": [ {...}, {...} ]}`, where each record has all the columns of `holdout_inputs.csv`: `trip_id, customer_id, driver_id, request_ts, pickup_zone, dropoff_zone, distance_km, surge_multiplier, est_fare, eta_estimate_min, weather, payment_method, service_level`.

Illustrative request (made-up values):

```json
{"records": [{"trip_id": 1, "customer_id": 20001, "driver_id": 30001,
  "request_ts": "2026-09-20 18:30:00", "pickup_zone": "Maadi", "dropoff_zone": "Zamalek",
  "distance_km": 8.2, "surge_multiplier": 1.2, "est_fare": 95.0, "eta_estimate_min": 6.5,
  "weather": "clear", "payment_method": "card", "service_level": "economy"}]}
```

Response: `{"predictions": [{"trip_id": 1, "p_fail": 0.0}]}` (one probability between 0 and 1 per record; the value shown is a placeholder).

Missing values (`null`), new customers or drivers and unseen categories are accepted. Old zone names are repaired, and an `est_fare` sent in piastres is converted back to EGP automatically.

### `POST /decide`
Same body as `/predict`. The service runs `predict.py` and then `policy.py` on the batch and returns:

```json
{"decisions": [{"trip_id": 1, "action": "NO_ACTION", "p_fail": 0.0, "est_loss": 50.0, "est_benefit": 0.0}],
 "summary": {"n_requests": 1, "capacity": 0, "budget": 3.0, "n_actions": 0,
             "actions_by_type": {"NO_ACTION": 1, "CONTACT_CUSTOMER": 0, "REASSIGN_DRIVER": 0, "OFFER_INCENTIVE": 0},
             "total_cost": 0.0, "est_benefit_total": 0.0,
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}}
```

Capacity and budget apply to the **batch you send**: at most ⌊15% of the records⌋ actions and 3 EGP per record. A batch of fewer than 7 requests therefore gets no actions. Money figures are **simulated estimates**, not observed profit.

### Errors
- `400` – `records` is empty.
- `500` – `predict.py` or `policy.py` failed or timed out (the message is in `detail`).

## Docker

Build from the team root, so the whole submission is in the build context:

```bash
docker build -f service/Dockerfile -t cairogo-api .
docker run -d --name cairogo-container -p 8000:8000 cairogo-api
curl http://localhost:8000/health
```

Expected answer: `{"status":"ok"}`. Check `/predict` and `/decide` with `test_request.py` as above, then stop the container:

```bash
docker stop cairogo-container
```

## How it works

For every call the service writes the records to a temporary CSV file, runs `python predict.py` (and, for `/decide`, `python policy.py`) in the team root, and returns the result as JSON. The API answers therefore equal the script outputs.

