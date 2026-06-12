"""
fetch_croatia_trails.py
-----------------------
Fetches hiking route relations in Croatia from the Overpass API
and saves a clean DataFrame as croatia_trails.csv.

Columns produced:
  id, name, name_hr, distance_km, ascent_m, descent_m,
  difficulty, route_type, network, operator, description,
  website, wikipedia, osm_url
"""

import requests
import pandas as pd
import math
import time

OVERPASS_URL = "https://overpass.kumi.systems/api/interpreter"

QUERY = """
[out:json][timeout:90];
area["name"="Hrvatska"]["boundary"="administrative"]["admin_level"="2"]->.croatia;
(
  relation["route"="hiking"](area.croatia);
  relation["route"="foot"](area.croatia);
);
out body;
>;
out skel qt;
"""


def fetch_overpass(query: str) -> dict:
    print("Querying Overpass API... (this may take 20-40s)")
    headers = {
        "User-Agent": "HikeApp/1.0 (portfolio project; contact@example.com)",
        "Accept": "application/json",
    }
    resp = requests.post(OVERPASS_URL, data={"data": query}, headers=headers, timeout=120)
    if not resp.ok:
        print(f"Status: {resp.status_code}")
        print(f"Response body: {resp.text[:1000]}")
        resp.raise_for_status()
    return resp.json()


def haversine(lat1, lon1, lat2, lon2) -> float:
    """Distance in km between two lat/lon points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))



def parse_relations(data: dict) -> pd.DataFrame:
    # node id -> (lat, lon)
    node_coords = {}
    # way id -> [node_id, ...]
    way_nodes = {}
    for el in data["elements"]:
        if el["type"] == "node":
            node_coords[el["id"]] = (el["lat"], el["lon"])
        elif el["type"] == "way":
            way_nodes[el["id"]] = el.get("nodes", [])

    def way_length_km(way_id):
        nids = way_nodes.get(way_id, [])
        total = 0.0
        for i in range(1, len(nids)):
            a, b = node_coords.get(nids[i-1]), node_coords.get(nids[i])
            if a and b:
                total += haversine(a[0], a[1], b[0], b[1])
        return total

    rows = []
    for el in data["elements"]:
        if el["type"] != "relation":
            continue

        tags = el.get("tags", {})
        members = el.get("members", [])

        dist_tag = tags.get("distance") or tags.get("length")
        if dist_tag:
            try:
                distance_km = round(float(str(dist_tag).replace(",", ".").replace(" km", "").strip()), 2)
            except ValueError:
                distance_km = None
        else:
            way_ids = [m["ref"] for m in members if m["type"] == "way"]
            total = sum(way_length_km(wid) for wid in way_ids)
            distance_km = round(total, 2) if total > 0 else None

        row = {
            "id":          el["id"],
            "name":        tags.get("name", ""),
            "name_hr":     tags.get("name:hr", ""),
            "distance_km": distance_km,
            "ascent_m":    tags.get("ascent"),
            "descent_m":   tags.get("descent"),
            "difficulty":  tags.get("difficulty") or tags.get("sac_scale", ""),
            "route_type":  tags.get("route", "hiking"),
            "network":     tags.get("network", ""),
            "operator":    tags.get("operator", ""),
            "description": tags.get("description") or tags.get("description:hr", ""),
            "website":     tags.get("website") or tags.get("url", ""),
            "wikipedia":   tags.get("wikipedia", ""),
            "osm_url":     f"https://www.openstreetmap.org/relation/{el['id']}",
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Clean up
    df = df[df["name"].str.strip() != ""]          # drop unnamed routes
    df = df.drop_duplicates(subset="id")

    # Normalise difficulty labels
    sac_map = {
        "hiking":                   "easy",
        "mountain_hiking":          "moderate",
        "demanding_mountain_hiking":"hard",
        "alpine_hiking":            "very hard",
        "demanding_alpine_hiking":  "expert",
        "difficult_alpine_hiking":  "expert",
    }
    df["difficulty"] = df["difficulty"].map(lambda x: sac_map.get(x, x) if x else "unknown")

    # Convert numeric columns
    for col in ["ascent_m", "descent_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("name").reset_index(drop=True)
    return df


def main():
    data = fetch_overpass(QUERY)

    total_elements = len(data.get("elements", []))
    print(f"Received {total_elements} elements from Overpass.")

    df = parse_relations(data)
    print(f"Parsed {len(df)} named hiking routes.")

    out_path = "../data/croatia_trails.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved → {out_path}")
    print("\nSample (first 5 rows):")
    print(df[["name", "distance_km", "difficulty", "network"]].head(10).to_string(index=False))

    print("\nDifficulty distribution:")
    print(df["difficulty"].value_counts().to_string())

    return df


if __name__ == "__main__":
    main()
