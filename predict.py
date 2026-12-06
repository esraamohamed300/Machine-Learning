
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import REQ, prep

ROOT = Path(__file__).resolve().parent


def score(df, bundle):
    X = prep(df.reindex(columns=REQ), bundle["lookups"])
    p = bundle["pipe"].predict_proba(X)[:, 1]
    if bundle.get("calib") is not None:
        p = bundle["calib"].predict(p)
    return np.clip(np.nan_to_num(np.asarray(p, float), nan=bundle["base_rate"]), 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    bundle = joblib.load(ROOT / "model.joblib")
    out = pd.DataFrame({"trip_id": df["trip_id"] if "trip_id" in df else np.arange(len(df)), "p_fail": score(df, bundle)})
    out.to_csv(a.output, index=False)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
