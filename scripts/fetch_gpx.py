"""
fetch_gpx.py
------------
Downloads GPX track data for all trails in croatia_trails.csv and saves
elevation profiles to trail_elevations.parquet.

Each row in the parquet has: url, distance_m (list), elevation_m (list)

Run once (or re-run to refresh):
    python fetch_gpx.py

Requires valid session cookies in .streamlit/secrets.toml:
    [planinarenje]
    keystone_uid = "..."
    this_sid     = "..."
"""

import base64
import math
import sys
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import toml
from bs4 import BeautifulSoup

sys.stdout.reconfigure(encoding="utf-8")

SECRETS_PATH = "../.streamlit/secrets.toml"
OUT_PATH = "../data/trail_elevations.parquet"
RATE_LIMIT = 0.4  # seconds between requests


def load_cookies():
    try:
        cfg = toml.load(SECRETS_PATH)
        creds = cfg.get("planinarenje", {})
        return creds["keystone_uid"], creds["this_sid"]
    except Exception as e:
        print(f"Could not load cookies from {SECRETS_PATH}: {e}")
        sys.exit(1)


def make_session(keystone_uid, this_sid):
    s = requests.Session()
    s.cookies.set("keystone.uid", keystone_uid, domain="planinarenje.hr")
    s.cookies.set("this.sid",     this_sid,     domain="planinarenje.hr")
    s.headers.update({"User-Agent": "Mozilla/5.0 (HikeApp/1.0 portfolio project)"})
    return s


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def extract_gpx(href: str):
    """Decode a base64 data URI and return (distances_m, elevations_m) or (None, None)."""
    try:
        b64 = href.split(",", 1)[1]
        gpx_xml = base64.b64decode(b64).decode("utf-8", errors="ignore")
        if "<gpx" not in gpx_xml.lower():
            return None, None

        root = ET.fromstring(gpx_xml)
        ns = {"g": "http://www.topografix.com/GPX/1/1"}
        points = root.findall(".//g:trkpt", ns)
        if not points:
            return None, None

        dists, elevs, cum = [], [], 0.0
        prev = None
        for pt in points:
            lat = float(pt.attrib["lat"])
            lon = float(pt.attrib["lon"])
            ele_tag = pt.find("g:ele", ns)
            if ele_tag is None:
                continue
            ele = float(ele_tag.text)
            if prev:
                cum += haversine(prev[0], prev[1], lat, lon)
            dists.append(round(cum, 1))
            elevs.append(round(ele, 2))
            prev = (lat, lon)

        return dists, elevs
    except Exception:
        return None, None


def fetch_trail_gpx(session, url):
    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        return None, None, f"request error: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    data_links = soup.find_all("a", href=lambda h: h and "base64," in (h or ""))

    for a in data_links:
        dists, elevs = extract_gpx(a["href"])
        if dists:
            return dists, elevs, "ok"

    # Check if logged in
    if "odjava" not in resp.text.lower() and "logout" not in resp.text.lower():
        return None, None, "not logged in"

    return None, None, "no gpx"


def main():
    keystone_uid, this_sid = load_cookies()
    session = make_session(keystone_uid, this_sid)

    df = pd.read_csv("../data/croatia_trails.csv")
    urls = df["url"].tolist()
    total = len(urls)
    print(f"Fetching GPX for {total} trails...\n")

    rows = []
    ok, no_gpx, errors = 0, 0, 0

    for i, url in enumerate(urls, 1):
        name = df.loc[df["url"] == url, "name"].iloc[0]
        print(f"[{i:3}/{total}] {name[:55]:<55}", end="  ")

        dists, elevs, status = fetch_trail_gpx(session, url)

        if status == "not logged in":
            print("\nERROR: Session cookies appear to have expired. Refresh them in .streamlit/secrets.toml.")
            break
        elif status == "ok":
            rows.append({"url": url, "distance_m": dists, "elevation_m": elevs})
            print(f"✓  {len(dists)} pts, {dists[-1]/1000:.1f} km")
            ok += 1
        elif status == "no gpx":
            print("— no GPX")
            no_gpx += 1
        else:
            print(f"✗  {status}")
            errors += 1

        time.sleep(RATE_LIMIT)

    result = pd.DataFrame(rows)
    result.to_parquet(OUT_PATH, index=False)

    print(f"\nDone. {ok} with GPX · {no_gpx} without · {errors} errors")
    print(f"Saved → {OUT_PATH}  ({result.memory_usage(deep=True).sum() / 1024:.0f} KB in memory)")


if __name__ == "__main__":
    main()
