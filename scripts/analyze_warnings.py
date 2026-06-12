"""
analyze_warnings.py
-------------------
Generates trail_warnings.csv by combining:
  Plan B — statistical anomaly detection (trails where stats contradict difficulty)
  Plan A — Claude API analysis of user comments (optional, requires ANTHROPIC_API_KEY)

Run after fetch_planinarenje.py and optionally fetch_comments.py.

Usage:
  python analyze_warnings.py              # stats only (no API key needed)
  python analyze_warnings.py --comments   # stats + Claude comment analysis
"""

import argparse
import os
import sys
import re
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ── Plan B: thresholds per difficulty ─────────────────────────────────────────
# Each rule: (stat_column, operator, threshold, warning_text_template)
STAT_RULES = {
    "easy": [
        ("elevation_gain_m", ">", 400,  "Labeled easy but elevation gain is {val:.0f} m"),
        ("avg_gradient_pct", ">", 15,   "Labeled easy but avg gradient is {val:.0f}%"),
        ("distance_km",      ">", 20,   "Labeled easy but distance is {val:.1f} km"),
        ("duration_min",     ">", 240,  "Labeled easy but duration is {val:.0f} min ({h:.1f} h)"),
    ],
    "medium": [
        ("elevation_gain_m", ">", 1200, "Labeled medium but elevation gain is {val:.0f} m"),
        ("avg_gradient_pct", ">", 30,   "Labeled medium but avg gradient is {val:.0f}%"),
        ("distance_km",      "<", 3,    "Labeled medium but distance is only {val:.1f} km"),
    ],
    "hard": [
        ("elevation_gain_m", "<", 200,  "Labeled hard but elevation gain is only {val:.0f} m"),
        ("distance_km",      "<", 2,    "Labeled hard but distance is only {val:.1f} km"),
    ],
    "expert": [
        ("elevation_gain_m", "<", 400,  "Labeled expert but elevation gain is only {val:.0f} m"),
    ],
}

# Easy trails with stats that suggest medium or harder
CROSS_RULES = [
    {
        "difficulty": "easy",
        "conditions": [("elevation_gain_m", ">", 600), ("avg_gradient_pct", ">", 18)],
        "warning": "Easy label but stats suggest medium/hard ({elevation_gain_m:.0f} m gain, {avg_gradient_pct:.0f}% gradient)",
    },
]


def run_stat_anomalies(df: pd.DataFrame) -> list[dict]:
    rows = []
    for _, trail in df.iterrows():
        diff = str(trail.get("difficulty", "")).strip().lower()
        url  = trail.get("url", "")
        name = trail.get("name", "")

        rules = STAT_RULES.get(diff, [])
        for col, op, thresh, tmpl in rules:
            val = trail.get(col)
            if pd.isna(val):
                continue
            triggered = (val > thresh) if op == ">" else (val < thresh)
            if triggered:
                text = tmpl.format(val=val, h=val / 60 if col == "duration_min" else 0)
                rows.append({"url": url, "name": name, "warning_type": "stat_anomaly", "warning_text": text})

        for rule in CROSS_RULES:
            if diff != rule["difficulty"]:
                continue
            all_met = True
            for col, op, thresh in rule["conditions"]:
                val = trail.get(col)
                if pd.isna(val):
                    all_met = False
                    break
                if op == ">" and val <= thresh:
                    all_met = False
                    break
                if op == "<" and val >= thresh:
                    all_met = False
                    break
            if all_met:
                text = rule["warning"].format(**{
                    k: trail.get(k, 0) for k in ["elevation_gain_m", "avg_gradient_pct", "distance_km"]
                })
                rows.append({"url": url, "name": name, "warning_type": "stat_anomaly", "warning_text": text})

    return rows


# ── Plan A: Claude comment analysis ───────────────────────────────────────────

SYSTEM_PROMPT = """You are analysing user comments from a Croatian hiking website.
Your job: decide if the comments suggest the trail's official stats (duration, difficulty,
distance, elevation) are inaccurate, misleading, or disputed by real hikers.

Reply with a JSON object with a single key "warnings" whose value is a list of strings.
Each string is one specific discrepancy you found (e.g. "Commenters report 5+ hours, but
official duration is 2 h"). If there are no meaningful discrepancies, return {"warnings": []}.
Keep each warning under 120 characters. Output ONLY valid JSON, no markdown fences."""


def analyse_comments_with_claude(trail_name: str, official: dict, comments: list[str]) -> list[str]:
    import anthropic
    import json

    client = anthropic.Anthropic()

    comments_block = "\n".join(f"- {c}" for c in comments[:30])  # cap context
    official_block = "\n".join(f"{k}: {v}" for k, v in official.items() if v is not None and str(v) != "nan")

    user_msg = (
        f"Trail: {trail_name}\n\n"
        f"Official stats:\n{official_block}\n\n"
        f"User comments ({len(comments)} total, showing up to 30):\n{comments_block}"
    )

    try:
        response = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = response.content[0].text.strip()
        data = json.loads(raw)
        return [w for w in data.get("warnings", []) if isinstance(w, str) and w.strip()]
    except Exception as e:
        print(f"  [Claude error] {trail_name}: {e}")
        return []


def run_comment_analysis(df: pd.DataFrame, comments_df: pd.DataFrame) -> list[dict]:
    import time

    rows = []
    grouped = comments_df.groupby("url")["text"].apply(list)
    trails_with_comments = grouped.index.tolist()
    total = len(trails_with_comments)

    print(f"\n[Plan A] Analysing {total} trails with comments via Claude API …")

    for i, url in enumerate(trails_with_comments, 1):
        trail_row = df[df["url"] == url]
        if trail_row.empty:
            continue
        t = trail_row.iloc[0]
        name = t.get("name", url)
        comments = grouped[url]

        official = {
            "difficulty": t.get("difficulty"),
            "distance_km": t.get("distance_km"),
            "duration_min": t.get("duration_min"),
            "elevation_gain_m": t.get("elevation_gain_m"),
            "avg_gradient_pct": t.get("avg_gradient_pct"),
        }

        print(f"  [{i}/{total}] {name[:55]}  ({len(comments)} comments)", end="  ", flush=True)
        warnings = analyse_comments_with_claude(name, official, comments)
        print(f"{len(warnings)} warning(s)")

        for w in warnings:
            rows.append({"url": url, "name": name, "warning_type": "comment_discrepancy", "warning_text": w})

        time.sleep(0.3)  # polite rate limit

    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate trail_warnings.csv")
    parser.add_argument("--comments", action="store_true",
                        help="Also run Plan A: Claude API comment analysis (requires ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    print("Loading croatia_trails.csv …")
    df = pd.read_csv("../data/croatia_trails.csv")
    df["elevation_gain_m"] = pd.to_numeric(df["elevation_gain_m"], errors="coerce")
    df["avg_gradient_pct"] = pd.to_numeric(df["avg_gradient_pct"], errors="coerce")
    df["distance_km"]      = pd.to_numeric(df["distance_km"],      errors="coerce")
    df["duration_min"]     = pd.to_numeric(df["duration_min"],     errors="coerce")
    print(f"  {len(df)} trails loaded.")

    all_warnings = []

    # ── Plan B ────────────────────────────────────────────────────────────────
    print("\n[Plan B] Running statistical anomaly detection …")
    stat_warnings = run_stat_anomalies(df)
    print(f"  {len(stat_warnings)} stat anomalies found.")
    all_warnings.extend(stat_warnings)

    # ── Plan A ────────────────────────────────────────────────────────────────
    if args.comments:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("\n[Plan A] ANTHROPIC_API_KEY not set — skipping comment analysis.")
        elif not os.path.exists("../data/trail_comments.csv"):
            print("\n[Plan A] trail_comments.csv not found — run fetch_comments.py first.")
        else:
            comments_df = pd.read_csv("../data/trail_comments.csv")
            comments_df = comments_df.dropna(subset=["text"])
            print(f"  Loaded {len(comments_df)} comments from {comments_df['url'].nunique()} trails.")
            comment_warnings = run_comment_analysis(df, comments_df)
            print(f"  {len(comment_warnings)} comment discrepancies found.")
            all_warnings.extend(comment_warnings)

    # ── Save ──────────────────────────────────────────────────────────────────
    result = pd.DataFrame(all_warnings, columns=["url", "name", "warning_type", "warning_text"])
    result = result.drop_duplicates().reset_index(drop=True)
    result.to_csv("../data/trail_warnings.csv", index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(result)} warnings → trail_warnings.csv")
    if not result.empty:
        print("\nWarning type breakdown:")
        print(result["warning_type"].value_counts().to_string())
        print("\nSample:")
        print(result[["name", "warning_type", "warning_text"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
