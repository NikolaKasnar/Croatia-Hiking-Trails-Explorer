"""
patch_hps_stats.py
------------------
Fills in missing elevation stats for all trails using trail_elevations.parquet.
Computes: distance_km, elevation_gain_m, elevation_loss_m,
          start_elevation_m, max_elevation_m, avg_gradient_pct, difficulty.
Updates hps_trails.csv (and planinarenje elevation fields) then regenerates all_trails.csv.

    python patch_hps_stats.py
"""

import sys
import pickle
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")


def full_stats_from_gpx(dists, elevs):
    """Return (distance_km, gain, loss, start_elev, max_elev) from GPX arrays."""
    if dists is None or elevs is None or len(dists) == 0 or len(elevs) == 0:
        return None, None, None, None, None
    elevs = list(elevs)
    dists = list(dists)
    distance_km   = round(dists[-1] / 1000, 2)
    gain          = sum(max(0,  elevs[i] - elevs[i - 1]) for i in range(1, len(elevs)))
    loss          = sum(max(0, -elevs[i] + elevs[i - 1]) for i in range(1, len(elevs)))
    start_elev    = round(elevs[0])
    max_elev      = round(max(elevs))
    return distance_km, round(gain), round(loss), start_elev, max_elev


def predict_difficulty(model_payload, distance_km, elevation_gain_m, avg_gradient_pct, duration_min):
    model = model_payload["model"]
    le    = model_payload["encoder"]
    X = np.array([[distance_km, elevation_gain_m, avg_gradient_pct, duration_min]])
    return le.inverse_transform([model.predict(X)[0]])[0]


def patch_df(df, elev_map, model_payload):
    """Fill missing elevation columns in-place for any DataFrame with a 'url' column."""
    elev_cols = ["start_elevation_m", "max_elevation_m", "elevation_loss_m",
                 "distance_km", "elevation_gain_m"]

    # Ensure columns exist
    for col in elev_cols:
        if col not in df.columns:
            df[col] = None

    needs_patch = df[elev_cols].isna().any(axis=1)
    print(f"  {needs_patch.sum()} rows with at least one missing elevation stat")

    fixed = 0
    for idx, row in df[needs_patch].iterrows():
        url = row.get("url")
        if url not in elev_map:
            continue

        dists, elevs = elev_map[url]
        dist, gain, loss, start_e, max_e = full_stats_from_gpx(dists, elevs)
        if dist is None:
            continue

        changed = False
        for col, val in [
            ("distance_km",       dist),
            ("elevation_gain_m",  gain),
            ("elevation_loss_m",  loss),
            ("start_elevation_m", start_e),
            ("max_elevation_m",   max_e),
        ]:
            if pd.isna(row.get(col)) and val is not None:
                df.at[idx, col] = val
                changed = True

        if changed:
            d = df.at[idx, "distance_km"]
            g = df.at[idx, "elevation_gain_m"]
            if d and g and d > 0:
                grad = round((g / (d * 1000)) * 100, 1)
                df.at[idx, "avg_gradient_pct"] = grad
                dur = row.get("duration_min")
                if pd.notna(dur):
                    try:
                        diff = predict_difficulty(model_payload, float(d), float(g), float(grad), float(dur))
                        df.at[idx, "difficulty"] = diff
                    except Exception:
                        pass
            fixed += 1

    print(f"  Fixed {fixed} rows.")
    return df


def main():
    print("Loading trail_elevations.parquet...")
    elev_df  = pd.read_parquet("../data/trail_elevations.parquet")
    elev_map = {row["url"]: (row["distance_m"], row["elevation_m"]) for _, row in elev_df.iterrows()}
    print(f"  {len(elev_map)} elevation profiles available")

    print("Loading ML model...")
    with open("../data/difficulty_model.pkl", "rb") as f:
        model_payload = pickle.load(f)

    print("\nPatching hps_trails.csv...")
    hps = pd.read_csv("../data/hps_trails.csv")
    hps = patch_df(hps, elev_map, model_payload)
    hps.to_csv("../data/hps_trails.csv", index=False, encoding="utf-8-sig")
    print("Saved → hps_trails.csv")

    print("\nPatching croatia_trails.csv...")
    plan = pd.read_csv("../data/croatia_trails.csv")
    plan = patch_df(plan, elev_map, model_payload)
    plan.to_csv("../data/croatia_trails.csv", index=False, encoding="utf-8-sig")
    print("Saved → croatia_trails.csv")

    # Regenerate all_trails.csv
    print("\nRegenerating all_trails.csv...")
    plan["source"]       = "planinarenje"
    plan["trail_number"] = None
    plan["society"]      = None
    plan["gpx_file"]     = None
    plan["description"]  = None
    plan["duration_h"]   = (pd.to_numeric(plan["duration_min"], errors="coerce") / 60).round(1)

    all_df = pd.concat([plan, hps], ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["name", "distance_km"], keep="first").reset_index(drop=True)
    all_df.to_csv("../data/all_trails.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(all_df)} trails → all_trails.csv")


if __name__ == "__main__":
    main()
