"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import os
import sys

import pandas as pd

pack = sys.argv[1]
df = pd.concat([pd.read_csv(os.path.join(pack, f), usecols=["customer_id", "request_failed"])
                for f in ("trips.csv", "recent_labelled.csv")], ignore_index=True)
hist = (df[df.request_failed == 0].groupby("customer_id").size().rename("completed_trips").reset_index()
        .sort_values("customer_id"))
hist.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_history.csv"), index=False)
print("wrote customer_history.csv")
