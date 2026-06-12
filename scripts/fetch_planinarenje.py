"""
fetch_planinarenje.py
---------------------
Scrapes hiking trail data from planinarenje.hr for all Croatian regions
and saves croatia_trails.csv.

Columns produced:
  name, region, destination, distance_km, duration_min, elevation_gain_m,
  elevation_loss_m, start_elevation_m, max_elevation_m, difficulty,
  difficulty_hr, trail_marking, seasons, avg_gradient_pct, url
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re

BASE_URL = "https://planinarenje.hr"

REGIONS = [
    "biokovo-i-zagora", "dalmacija", "dalmatinska-zagora",
    "dubrovacko-podrucje", "gorski-kotar-juzni-dio", "gorski-kotar-sjeverni-dio",
    "hrvatsko-zagorje-i-medimurje", "istra", "jadranski-otoci-juzni-dio",
    "jadranski-otoci-sjeverni-dio", "juzni-velebit",
    "karlovacko-pokuplje-banovina-i-kordun", "lika", "medvednica",
    "moslovacka-gora-i-bilogora", "samoborsko-gorje", "sjeverni-velebit",
    "slavonija", "srednji-velebit", "zumberacka-gora",
]

DIFFICULTY_MAP = {
    "lagana":           "easy",
    "laka":             "easy",
    "teža":             "medium",
    "srednje laka":     "medium",
    "srednje teška":    "medium",
    "srednje tezka":    "medium",
    "teška":            "hard",
    "tezka":            "hard",
    "jako teška":       "hard",
    "jako tezka":       "hard",
    "vrlo teška":       "hard",
    "vrlo tezka":       "hard",
    "ekstremno teška":  "expert",
    "iznimno teška":    "expert",
    "iznimno tezka":    "expert",
}

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "HikeApp/1.0 (portfolio project)",
    "Accept-Language": "hr,en;q=0.9",
})


def get_soup(url: str, retries: int = 3) -> BeautifulSoup | None:
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=15)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "html.parser")
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  Failed {url}: {e}")
                return None


def get_destination_urls(region_slug: str) -> list[dict]:
    url = f"{BASE_URL}/podrucja/{region_slug}"
    soup = get_soup(url)
    if not soup:
        return []
    destinations = []
    for a in soup.select("a[href*='/odredista/']"):
        href = a["href"]
        if not href.startswith("http"):
            href = BASE_URL + href
        name = a.get_text(strip=True)
        destinations.append({"name": name, "url": href})
    return destinations


def get_trail_urls(destination_url: str) -> list[str]:
    soup = get_soup(destination_url)
    if not soup:
        return []
    urls = []
    for a in soup.select("a[href*='/staze/']"):
        href = a["href"]
        if not href.startswith("http"):
            href = BASE_URL + href
        if href not in urls:
            urls.append(href)
    return urls


def parse_number(text: str) -> float | None:
    if not text:
        return None
    cleaned = re.sub(r"[^\d.,]", "", text).replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def scrape_trail(url: str, region: str, destination: str) -> dict | None:
    soup = get_soup(url)
    if not soup:
        return None

    # Trail name — usually h1 or the page title
    name_tag = soup.select_one("h1") or soup.select_one("h2")
    name = name_tag.get_text(strip=True) if name_tag else url.split("/staze/")[1].split("?")[0]

    def find_stat(labels: list[str]) -> str | None:
        """Find a stat value by searching for label text near data elements."""
        for label in labels:
            for tag in soup.find_all(string=re.compile(label, re.IGNORECASE)):
                parent = tag.parent
                # Look for the value in the same or next sibling element
                for sibling in [parent, parent.parent]:
                    if sibling:
                        text = sibling.get_text(" ", strip=True)
                        # Extract numbers/values after the label
                        after = re.split(label, text, flags=re.IGNORECASE, maxsplit=1)
                        if len(after) > 1 and after[1].strip():
                            return after[1].strip().split()[0]
        return None

    page_text = soup.get_text(" ", strip=True).lower()

    # Parse stat fields — labels in .side-list__section__left, values in sibling div
    stats = {}
    for left in soup.select(".side-list__section__left"):
        label = left.get_text(strip=True).rstrip(":")
        right = left.find_next_sibling()
        if right:
            stats[label] = right.get_text(" ", strip=True)

    def get_stat(*keys):
        for k in keys:
            for stat_key, val in stats.items():
                if k.lower() in stat_key.lower():
                    return val
        return None

    distance_raw    = get_stat("Ukupna duljina")
    duration_raw    = get_stat("Vrijeme trajanja")
    gain_raw        = get_stat("Uk. vis. raz. uspona")
    loss_raw        = get_stat("Uk. vis. raz. silaska")
    start_elev_raw  = get_stat("Visina polazišta")
    max_elev_raw    = get_stat("Maksimalna visina")
    gradient_raw    = get_stat("Prosječni nagib")
    marking_raw     = get_stat("Markacija staze")
    difficulty_raw  = get_stat("Zahtjevnost staze")

    # Parse duration to minutes
    duration_min = None
    if duration_raw:
        h_match = re.search(r"(\d+)\s*h", duration_raw)
        m_match = re.search(r"(\d+)\s*min", duration_raw)
        hours   = int(h_match.group(1)) if h_match else 0
        minutes = int(m_match.group(1)) if m_match else 0
        duration_min = hours * 60 + minutes if (hours or minutes) else None

    # Difficulty from stat field, fallback to page text scan
    difficulty_hr = None
    if difficulty_raw:
        difficulty_hr = difficulty_raw.strip().lower()
    else:
        for hr_label in sorted(DIFFICULTY_MAP.keys(), key=len, reverse=True):
            if hr_label in page_text:
                difficulty_hr = hr_label
                break
    difficulty = DIFFICULTY_MAP.get(difficulty_hr, "unknown") if difficulty_hr else "unknown"

    # Seasons
    season_keywords = {"proljeće": "spring", "ljeto": "summer", "jesen": "autumn", "zima": "winter"}
    seasons = [eng for hr, eng in season_keywords.items() if hr in page_text]

    return {
        "name":               name,
        "region":             region,
        "destination":        destination,
        "distance_km":        parse_number(distance_raw),
        "duration_min":       duration_min,
        "elevation_gain_m":   parse_number(gain_raw),
        "elevation_loss_m":   parse_number(loss_raw),
        "start_elevation_m":  parse_number(start_elev_raw),
        "max_elevation_m":    parse_number(max_elev_raw),
        "avg_gradient_pct":   parse_number(gradient_raw),
        "trail_marking":      marking_raw,
        "difficulty":         difficulty,
        "difficulty_hr":      difficulty_hr,
        "seasons":            ", ".join(seasons),
        "url":                url,
    }


def main():
    all_trails = []
    seen_urls = set()

    for region in REGIONS:
        print(f"\nRegion: {region}")
        destinations = get_destination_urls(region)
        print(f"  {len(destinations)} destinations found")
        time.sleep(0.5)

        for dest in destinations:
            print(f"  Destination: {dest['name']}")
            trail_urls = get_trail_urls(dest["url"])
            print(f"    {len(trail_urls)} trails found")
            time.sleep(0.5)

            for trail_url in trail_urls:
                if trail_url in seen_urls:
                    continue
                seen_urls.add(trail_url)

                trail = scrape_trail(trail_url, region, dest["name"])
                if trail:
                    all_trails.append(trail)
                    print(f"    + {trail['name'][:60]}  [{trail['difficulty']}]  {trail['distance_km']} km")
                time.sleep(0.4)  # polite rate limit

    df = pd.DataFrame(all_trails)
    df = df.drop_duplicates(subset="url").reset_index(drop=True)

    out_path = "../data/croatia_trails.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} trails -> {out_path}")

    print("\nDifficulty distribution:")
    print(df["difficulty"].value_counts().to_string())
    print("\nSample:")
    print(df[["name", "distance_km", "elevation_gain_m", "difficulty", "region"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
