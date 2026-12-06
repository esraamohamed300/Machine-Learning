
import numpy as np
import pandas as pd

REQ = ["trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone",
       "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "weather",
       "payment_method", "service_level"]


LEAK = ["actual_trip_time_min", "cancel_reason", "fare_final", "support_ticket_flag"]


ZONE_FIX = {"Downtown": "Downtown District", "Qalyub": "Qalyub District"}


SHIFT_FIELD, SHIFT_DAY, SHIFT_FACTOR = "est_fare", "2026-09-02", 100.0

FARE_PER_KM_CUT = 200.0

INCENTIVE_DAY = "2026-09-02"   

NUM = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "fare_per_km", "log_fare",
       "hour", "dow", "is_weekend", "night", "eta_missing", "weather_missing", "pickup_metro",
       "dropoff_metro", "same_type", "drv_exp", "drv_tenure_days", "drv_rating", "drv_rating_missing",
       "drv_home_pickup", "cust_age_days", "cust_home_pickup", "incentive"]
CAT = ["weather", "payment_method", "service_level", "pickup_zone", "dropoff_zone", "pickup_type",
       "dropoff_type", "drv_vehicle", "cust_tier", "cust_channel"]


def _zone(s):
    s = s.astype("object").where(pd.notna(s), None)
    s = pd.Series([None if v is None else str(v).strip() for v in s], index=s.index, dtype="object")
    return s.replace(ZONE_FIX)


def build_lookups(zones, drivers, customers):
    """Small side tables (allowed by PREDICT_CONTRACT.md) stored inside model.joblib."""
    z = zones.copy()
    d = drivers.copy(); d["home_zone"] = _zone(d.home_zone)
    c = customers.copy(); c["home_zone"] = _zone(c.home_zone)
    return {
        "zones": z.set_index("zone_name")[["zone_type", "has_metro"]],
        "drivers": d.set_index("driver_id")[["vehicle_type", "experience_months", "rating_avg", "join_date", "home_zone"]],
        "customers": c.set_index("customer_id")[["signup_date", "channel", "loyalty_tier", "home_zone"]],
    }


def repair(df):
    """Zone-name repair + unit repair + type coercion. Returns (frame, timestamps)."""
    df = df.copy()
    for c in REQ:
        if c not in df:
            df[c] = np.nan
    for c in ("pickup_zone", "dropoff_zone"):
        df[c] = _zone(df[c])
    for c in ("distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "customer_id", "driver_id"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("weather", "payment_method", "service_level"):
        df[c] = df[c].astype("object").where(pd.notna(df[c]), None)
        df[c] = df[c].map(lambda v: None if v is None else str(v).strip().lower())
    ts = pd.to_datetime(df["request_ts"], errors="coerce")
    fpk = df.est_fare / df.distance_km.clip(lower=0.5)
    # unit signature first; the release date decides only when fare per km cannot be computed
    piastres = (fpk > FARE_PER_KM_CUT) | (fpk.isna() & (ts >= pd.Timestamp(SHIFT_DAY)) & (df.est_fare > 1000))
    piastres = piastres.fillna(False).astype(bool)
    df.loc[piastres, SHIFT_FIELD] = df.loc[piastres, SHIFT_FIELD] / SHIFT_FACTOR
    return df, ts


def prep(df, lk):
    """Model input frame (request-time information only)."""
    df, ts = repair(df)
    out = pd.DataFrame(index=df.index)
    for c in ("distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"):
        out[c] = df[c]
    out["fare_per_km"] = df.est_fare / df.distance_km.clip(lower=0.5)
    out["log_fare"] = np.log1p(df.est_fare.clip(lower=0))
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.dayofweek
    out["is_weekend"] = ts.dt.dayofweek.isin([4, 5]).astype(float).where(ts.notna())   # Fri/Sat in Egypt
    out["night"] = ((ts.dt.hour >= 23) | (ts.dt.hour < 4)).astype(float).where(ts.notna())
    out["eta_missing"] = df.eta_estimate_min.isna().astype(int)
    out["weather_missing"] = df.weather.isna().astype(int)
    out["incentive"] = (ts >= pd.Timestamp(INCENTIVE_DAY)).astype(float).where(ts.notna())
    for c in ("weather", "payment_method", "service_level", "pickup_zone", "dropoff_zone"):
        out[c] = df[c].fillna("missing").astype(str)
    z, d, cu = lk["zones"], lk["drivers"], lk["customers"]
    out["pickup_type"] = df.pickup_zone.map(z.zone_type).fillna("unknown").astype(str)
    out["dropoff_type"] = df.dropoff_zone.map(z.zone_type).fillna("unknown").astype(str)
    out["pickup_metro"] = pd.to_numeric(df.pickup_zone.map(z.has_metro), errors="coerce")
    out["dropoff_metro"] = pd.to_numeric(df.dropoff_zone.map(z.has_metro), errors="coerce")
    out["same_type"] = (out.pickup_type == out.dropoff_type).astype(int)
    out["drv_exp"] = pd.to_numeric(df.driver_id.map(d.experience_months), errors="coerce")
    out["drv_tenure_days"] = (ts - pd.to_datetime(df.driver_id.map(d.join_date), errors="coerce")).dt.days
    out["drv_rating"] = pd.to_numeric(df.driver_id.map(d.rating_avg), errors="coerce")
    out["drv_rating_missing"] = out.drv_rating.isna().astype(int)
    out["drv_vehicle"] = df.driver_id.map(d.vehicle_type).fillna("unknown").astype(str)
    out["drv_home_pickup"] = (df.driver_id.map(d.home_zone) == df.pickup_zone).astype(int)
    out["cust_tier"] = df.customer_id.map(cu.loyalty_tier).fillna("unknown").astype(str)
    out["cust_channel"] = df.customer_id.map(cu.channel).fillna("unknown").astype(str)
    out["cust_age_days"] = (ts - pd.to_datetime(df.customer_id.map(cu.signup_date), errors="coerce")).dt.days
    out["cust_home_pickup"] = (df.customer_id.map(cu.home_zone) == df.pickup_zone).astype(int)
    return out[NUM + CAT]
