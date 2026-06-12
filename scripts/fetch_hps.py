"""
fetch_hps.py
------------
Fetches all trails from the HPS (Hrvatski planinarski savez) registry API,
downloads real GPX elevation data for each trail, predicts difficulty using
our trained Random Forest model, and merges with croatia_trails.csv into
all_trails.csv. Also saves HPS elevation profiles to hps_elevations.parquet.

Run after train_model.py:
    python fetch_hps.py
"""

import sys
import re
import json
import base64
import pickle
import math
import time
import xml.etree.ElementTree as ET

import requests
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

API_BASE      = "https://kppapit.perodaktil.homeip.net:44301/kppapi"
LIST_URL      = f"{API_BASE}/api.putovi_podrucja"
FILE_API_URL  = "https://info.hps.hr/putovi/api/api.dodaj_file_json?file_={gpx_file}"
PAGE_SIZE     = 100
RATE_LIMIT    = 0.3

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "HikeApp/1.0 (portfolio project)"})
SESSION.verify = False

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

REGION_MAP = {
    "BIOKOVO":               "biokovo-i-zagora",
    "ZAGORA":                "biokovo-i-zagora",
    "DALMACIJA":             "dalmacija",
    "DALMATINSKA ZAGORA":    "dalmatinska-zagora",
    "DUBROVAČKO":            "dubrovacko-podrucje",
    "GORSKI KOTAR južni":    "gorski-kotar-juzni-dio",
    "GORSKI KOTAR sjeverni": "gorski-kotar-sjeverni-dio",
    "ZAGORJE":               "hrvatsko-zagorje-i-medimurje",
    "MEĐIMURJE":             "hrvatsko-zagorje-i-medimurje",
    "ISTRA":                 "istra",
    "JADRANSKI OTOCI JUG":    "jadranski-otoci-juzni-dio",
    "JADRANSKI OTOCI SJEVER": "jadranski-otoci-sjeverni-dio",
    "JADRANSKI OTOCI južni":  "jadranski-otoci-juzni-dio",
    "JADRANSKI OTOCI sjeverni": "jadranski-otoci-sjeverni-dio",
    "JUŽNI VELEBIT":         "juzni-velebit",
    "KARLOVAČKO":            "karlovacko-pokuplje-banovina-i-kordun",
    "BANOVINA":              "karlovacko-pokuplje-banovina-i-kordun",
    "KORDUN":                "karlovacko-pokuplje-banovina-i-kordun",
    "LIKA":                  "lika",
    "MEDVEDNICA":            "medvednica",
    "MOSLAVAČKA":            "moslovacka-gora-i-bilogora",
    "BILOGORA":              "moslovacka-gora-i-bilogora",
    "SAMOBORSKO":            "samoborsko-gorje",
    "SJEVERNI VELEBIT":      "sjeverni-velebit",
    "SLAVONIJA":             "slavonija",
    "SREDNJI VELEBIT":       "srednji-velebit",
    "ŽUMBERAČKA":            "zumberacka-gora",
}


def map_region(podrucje: str) -> str:
    p = podrucje.upper()
    for key, slug in REGION_MAP.items():
        if key.upper() in p:
            return slug
    return podrucje.strip()


def parse_duration(time_str) -> float | None:
    if not time_str:
        return None
    m = re.match(r"(\d+):(\d+)", str(time_str).strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlam = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def parse_gpx(gpx_xml: str):
    """Return (distances_m, elevations_m) lists from GPX XML string."""
    try:
        root = ET.fromstring(gpx_xml.lstrip("﻿"))  # strip BOM
        for ns_uri in ["http://www.topografix.com/GPX/1/1", "http://www.topografix.com/GPX/1/0", ""]:
            ns = {"g": ns_uri} if ns_uri else {}
            prefix = "g:" if ns_uri else ""
            points = root.findall(f".//{prefix}trkpt", ns)
            if points:
                break
        if not points:
            return None, None

        dists, elevs, cum, prev = [], [], 0.0, None
        for pt in points:
            lat, lon = float(pt.attrib["lat"]), float(pt.attrib["lon"])
            ele_tag = pt.find(f"{prefix}ele", ns)
            if ele_tag is None:
                continue
            if prev:
                cum += haversine(prev[0], prev[1], lat, lon)
            dists.append(round(cum, 1))
            elevs.append(round(float(ele_tag.text), 2))
            prev = (lat, lon)

        return (dists, elevs) if dists else (None, None)
    except Exception:
        return None, None


def stats_from_gpx(dists, elevs):
    """Compute all elevation stats from parsed GPX track points."""
    if not dists or not elevs:
        return None, None, None, None, None
    distance_km = round(dists[-1] / 1000, 2)
    gain        = sum(max(0,  elevs[i] - elevs[i - 1]) for i in range(1, len(elevs)))
    loss        = sum(max(0, -elevs[i] + elevs[i - 1]) for i in range(1, len(elevs)))
    start_elev  = round(elevs[0])
    max_elev    = round(max(elevs))
    return distance_km, round(gain), round(loss), start_elev, max_elev


def fetch_gpx_profile(gpx_file: str):
    """Download GPX from HPS file API and parse into elevation profile."""
    if not gpx_file:
        return None, None
    try:
        url = FILE_API_URL.format(gpx_file=gpx_file)
        r = SESSION.get(url, timeout=15)
        r.raise_for_status()
        data = json.loads(r.text.replace("\n", "").replace("\r", ""))
        gpx_xml = base64.b64decode(data["file"]).decode("utf-8", errors="ignore")
        return parse_gpx(gpx_xml)
    except Exception:
        return None, None


def fetch_all_trails():
    """Fetch all trails using the API's page_/page_rows_ pagination."""
    # Get total count from first page
    r = SESSION.get(LIST_URL, params={"page_": 0, "page_rows_": PAGE_SIZE, "qry_": ""}, timeout=15)
    r.raise_for_status()
    data = r.json()
    total = data.get("recordsTotal", 0)
    records = data.get("records", [])
    print(f"Total trails in HPS registry: {total}")
    print(f"  Page 0: {len(records)} records")

    page = 1
    while len(records) < total:
        r = SESSION.get(LIST_URL, params={"page_": page, "page_rows_": PAGE_SIZE, "qry_": ""}, timeout=15)
        r.raise_for_status()
        batch = r.json().get("records", [])
        if not batch:
            break
        records.extend(batch)
        print(f"  Page {page}: {len(records)}/{total} records fetched")
        page += 1
        time.sleep(0.2)

    return records


def fetch_detail(url_pregled: str) -> dict:
    try:
        r = SESSION.get(url_pregled, timeout=15)
        r.raise_for_status()
        items = r.json()
        return items[0] if items else {}
    except Exception:
        return {}


def load_model():
    with open("../data/difficulty_model.pkl", "rb") as f:
        return pickle.load(f)


def predict_difficulty(model_payload, distance_km, elevation_gain_m, avg_gradient_pct, duration_min):
    model = model_payload["model"]
    le    = model_payload["encoder"]
    X = np.array([[distance_km, elevation_gain_m, avg_gradient_pct, duration_min]])
    return le.inverse_transform([model.predict(X)[0]])[0]


def main():
    print("Loading ML model...")
    model_payload = load_model()

    print("Fetching trail list from HPS API...")
    records = fetch_all_trails()
    total = len(records)
    print(f"Fetched {total} trails total.\n")

    rows = []
    elev_rows = []

    for i, rec in enumerate(records, 1):
        name       = rec.get("naziv", "")
        region_raw = rec.get("naziv_podrucja", "")
        print(f"[{i:4}/{total}] {name[:50]:<50}", end="  ")

        detail = fetch_detail(rec.get("url_pregled", ""))

        distance_km      = detail.get("duljina") or rec.get("duljina_puta")
        duration_min     = parse_duration(detail.get("vrijeme_hoda") or rec.get("vrijeme_hoda"))
        elevation_gain_m = detail.get("visinska_razlika")
        gpx_file         = detail.get("gpx", "")
        start_pt         = detail.get("pocetak", "")
        end_pt           = detail.get("kraj", "")
        society          = detail.get("drustvo") or rec.get("udruga", "")
        trail_num        = detail.get("broj_puta")
        description      = detail.get("opis", "")
        api_url          = rec.get("url_pregled", "")
        _id_match        = re.search(r'id_=(\d+)', api_url)
        url              = f"https://info.hps.hr/putovi/putovi/{_id_match.group(1)}" if _id_match else api_url

        # Estimate gradient
        avg_gradient_pct = None
        if elevation_gain_m and distance_km and distance_km > 0:
            avg_gradient_pct = round((elevation_gain_m / (distance_km * 1000)) * 100, 1)

        # Predict difficulty
        difficulty = "unknown"
        if all(v is not None for v in [distance_km, elevation_gain_m, avg_gradient_pct, duration_min]):
            try:
                difficulty = predict_difficulty(
                    model_payload,
                    float(distance_km), float(elevation_gain_m),
                    float(avg_gradient_pct), float(duration_min),
                )
            except Exception:
                pass

        # Fetch GPX elevation profile
        gpx_dists, gpx_elevs = fetch_gpx_profile(gpx_file)
        gpx_status = f"{len(gpx_dists)} pts" if gpx_dists else "no gpx"

        # Fill in stats from GPX
        gpx_dist, gpx_gain, gpx_loss, gpx_start, gpx_max = stats_from_gpx(gpx_dists, gpx_elevs)
        if distance_km is None:      distance_km      = gpx_dist
        if elevation_gain_m is None: elevation_gain_m = gpx_gain
        elevation_loss_m   = gpx_loss
        start_elevation_m  = gpx_start
        max_elevation_m    = gpx_max

        # Compute gradient and predict difficulty
        if elevation_gain_m and distance_km and distance_km > 0:
            avg_gradient_pct = round((elevation_gain_m / (distance_km * 1000)) * 100, 1)
        if all(v is not None for v in [distance_km, elevation_gain_m, avg_gradient_pct, duration_min]):
            try:
                difficulty = predict_difficulty(
                    model_payload,
                    float(distance_km), float(elevation_gain_m),
                    float(avg_gradient_pct), float(duration_min),
                )
            except Exception:
                pass

        print(f"[{difficulty}]  {gpx_status}")

        if not gpx_dists:
            print(f"       → skipped (no GPX)")
            continue

        elev_rows.append({"url": url, "distance_m": gpx_dists, "elevation_m": gpx_elevs})

        rows.append({
            "name":             name,
            "region":           map_region(region_raw),
            "destination":      f"{start_pt} — {end_pt}" if (start_pt or end_pt) else "",
            "distance_km":      distance_km,
            "duration_min":     duration_min,
            "duration_h":       round(duration_min / 60, 1) if duration_min else None,
            "elevation_gain_m": elevation_gain_m,
            "elevation_loss_m":  elevation_loss_m,
            "start_elevation_m": start_elevation_m,
            "max_elevation_m":   max_elevation_m,
            "avg_gradient_pct": avg_gradient_pct,
            "trail_marking":    None,
            "difficulty":       difficulty,
            "difficulty_hr":    None,
            "seasons":          "",
            "url":              url,
            "round_trip":       False,
            "source":           "hps",
            "trail_number":     trail_num,
            "society":          society,
            "gpx_file":         gpx_file,
            "description":      description,
        })

        time.sleep(RATE_LIMIT)

    # Save HPS trails
    hps_df = pd.DataFrame(rows)
    hps_df.to_csv("../data/hps_trails.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(hps_df)} HPS trails → hps_trails.csv")

    # Save HPS elevation profiles
    if elev_rows:
        elev_df = pd.DataFrame(elev_rows)
        # Merge with existing planinarenje elevations if present
        if pd.io.common.file_exists("../data/trail_elevations.parquet"):
            existing = pd.read_parquet("../data/trail_elevations.parquet")
            elev_df = pd.concat([existing, elev_df], ignore_index=True).drop_duplicates(subset="url")
        elev_df.to_parquet("../data/trail_elevations.parquet", index=False)
        print(f"Saved {len(elev_rows)} elevation profiles → trail_elevations.parquet")

    print(f"\nDifficulty distribution:")
    print(hps_df["difficulty"].value_counts().to_string())

    # Merge with planinarenje data
    print("\nMerging with croatia_trails.csv...")
    plan_df = pd.read_csv("../data/croatia_trails.csv")
    plan_df["source"]       = "planinarenje"
    plan_df["trail_number"] = None
    plan_df["society"]      = None
    plan_df["gpx_file"]     = None
    plan_df["description"]  = None
    plan_df["duration_h"]   = (pd.to_numeric(plan_df["duration_min"], errors="coerce") / 60).round(1)

    all_df = pd.concat([plan_df, hps_df], ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["name", "distance_km"], keep="first").reset_index(drop=True)
    all_df.to_csv("../data/all_trails.csv", index=False, encoding="utf-8-sig")
    print(f"Merged: {len(plan_df)} planinarenje + {len(hps_df)} HPS = {len(all_df)} total (after dedup)")
    print(f"Saved → all_trails.csv")


if __name__ == "__main__":
    main()
