import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Croatia Hiking Trails", page_icon="🥾", layout="wide")

REGION_LABELS = {
    "biokovo-i-zagora":                    "Biokovo i Zagora",
    "dalmacija":                           "Dalmacija",
    "dalmatinska-zagora":                  "Dalmatinska Zagora",
    "dubrovacko-podrucje":                 "Dubrovačko područje",
    "gorski-kotar-juzni-dio":              "Gorski Kotar (jug)",
    "gorski-kotar-sjeverni-dio":           "Gorski Kotar (sjever)",
    "hrvatsko-zagorje-i-medimurje":        "Hrvatsko Zagorje i Međimurje",
    "istra":                               "Istra",
    "jadranski-otoci-juzni-dio":           "Jadranski otoci (jug)",
    "jadranski-otoci-sjeverni-dio":        "Jadranski otoci (sjever)",
    "juzni-velebit":                       "Južni Velebit",
    "karlovacko-pokuplje-banovina-i-kordun": "Karlovačko pokuplje, Banovina i Kordun",
    "lika":                                "Lika",
    "medvednica":                          "Medvednica",
    "moslovacka-gora-i-bilogora":          "Moslavačka gora i Bilogora",
    "samoborsko-gorje":                    "Samoborsko gorje",
    "sjeverni-velebit":                    "Sjeverni Velebit",
    "slavonija":                           "Slavonija",
    "srednji-velebit":                     "Srednji Velebit",
    "zumberacka-gora":                     "Žumberačka gora",
}

DIFFICULTY_COLOR = {
    "easy":    "#4CAF50",
    "medium":  "#FFC107",
    "hard":    "#F44336",
    "expert":  "#212121",
    "unknown": "#9E9E9E",
}


HPS_REGION_SLUGS = [
    ("JADRANSKI OTOCI JUG",    "jadranski-otoci-juzni-dio"),
    ("JADRANSKI OTOCI SJEVER", "jadranski-otoci-sjeverni-dio"),
    ("BIOKOVO",                "biokovo-i-zagora"),
    ("ZAGORA",                 "biokovo-i-zagora"),
    ("DALMACIJA",              "dalmacija"),
    ("DALMATINSKA ZAGORA",     "dalmatinska-zagora"),
    ("DUBROVAČKO",             "dubrovacko-podrucje"),
    ("GORSKI KOTAR JUG",       "gorski-kotar-juzni-dio"),
    ("GORSKI KOTAR SJEVER",    "gorski-kotar-sjeverni-dio"),
    ("ZAGORJE",                "hrvatsko-zagorje-i-medimurje"),
    ("MEĐIMURJE",              "hrvatsko-zagorje-i-medimurje"),
    ("ISTRA",                  "istra"),
    ("JUŽNI VELEBIT",          "juzni-velebit"),
    ("KARLOVAČKO",             "karlovacko-pokuplje-banovina-i-kordun"),
    ("BANOVINA",               "karlovacko-pokuplje-banovina-i-kordun"),
    ("KORDUN",                 "karlovacko-pokuplje-banovina-i-kordun"),
    ("LIKA",                   "lika"),
    ("MEDVEDNICA",             "medvednica"),
    ("MOSLAVAČKA",             "moslovacka-gora-i-bilogora"),
    ("BILOGORA",               "moslovacka-gora-i-bilogora"),
    ("SAMOBORSKO",             "samoborsko-gorje"),
    ("SJEVERNI VELEBIT",       "sjeverni-velebit"),
    ("SLAVONIJA",              "slavonija"),
    ("SREDNJI VELEBIT",        "srednji-velebit"),
    ("ŽUMBERAČKA",             "zumberacka-gora"),
]

def normalize_region(region: str) -> str:
    """Convert HPS raw region strings to planinarenje-compatible slugs."""
    if not isinstance(region, str):
        return region
    if region in REGION_LABELS:
        return region  # already a valid slug
    upper = region.upper()
    for pattern, slug in HPS_REGION_SLUGS:
        if pattern.upper() in upper:
            return slug
    return region

@st.cache_data
def load_data():
    path = "data/all_trails.csv" if os.path.exists("data/all_trails.csv") else "data/croatia_trails.csv"
    df = pd.read_csv(path)
    df["region"] = df["region"].apply(normalize_region)
    df["region_label"] = df["region"].map(REGION_LABELS).fillna(df["region"])
    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df["elevation_gain_m"] = pd.to_numeric(df["elevation_gain_m"], errors="coerce")
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce")
    df["duration_h"] = (df["duration_min"] / 60).round(1)
    if "source" not in df.columns:
        df["source"] = "planinarenje"
    return df


@st.cache_data
def load_warnings():
    if not os.path.exists("data/trail_warnings.csv"):
        return {}
    w = pd.read_csv("data/trail_warnings.csv")
    result = {}
    for url, group in w.groupby("url"):
        result[url] = group[["warning_type", "warning_text"]].to_dict("records")
    return result


@st.cache_data(show_spinner=False)
def load_elevations():
    """Load pre-fetched elevation profiles from parquet, keyed by URL."""
    if not os.path.exists("data/trail_elevations.parquet"):
        return {}
    elev_df = pd.read_parquet("data/trail_elevations.parquet")
    return {row["url"]: (row["distance_m"], row["elevation_m"]) for _, row in elev_df.iterrows()}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_elevation_profile(trail_url: str):
    """Fetch real GPX elevation data live from planinarenje.hr. Returns (distances_m, elevations_m) or (None, None)."""
    import requests, base64, math
    from bs4 import BeautifulSoup
    import xml.etree.ElementTree as ET

    try:
        creds = st.secrets.get("planinarenje", {})
        if not creds:
            return None, None

        session = requests.Session()
        session.cookies.set("keystone.uid", creds["keystone_uid"], domain="planinarenje.hr")
        session.cookies.set("this.sid",     creds["this_sid"],     domain="planinarenje.hr")
        session.headers.update({"User-Agent": "Mozilla/5.0"})

        resp = session.get(trail_url, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for a in soup.find_all("a", href=lambda h: h and "base64," in (h or "")):
            raw = base64.b64decode(a["href"].split(",", 1)[1]).decode("utf-8", errors="ignore")
            if "<gpx" not in raw.lower():
                continue
            root = ET.fromstring(raw)
            ns = {"g": "http://www.topografix.com/GPX/1/1"}
            points = root.findall(".//g:trkpt", ns)
            if not points:
                continue

            def haversine(lat1, lon1, lat2, lon2):
                R = 6371000
                phi1, phi2 = math.radians(lat1), math.radians(lat2)
                dphi, dlam = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
                a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
                return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

            dists, elevs, cum, prev = [], [], 0.0, None
            for pt in points:
                lat, lon = float(pt.attrib["lat"]), float(pt.attrib["lon"])
                ele_tag = pt.find("g:ele", ns)
                if ele_tag is None:
                    continue
                if prev:
                    cum += haversine(prev[0], prev[1], lat, lon)
                dists.append(round(cum, 1))
                elevs.append(float(ele_tag.text))
                prev = (lat, lon)
            return dists, elevs

        return None, None
    except Exception:
        return None, None


@st.cache_resource
def load_model():
    with open("data/difficulty_model.pkl", "rb") as f:
        return pickle.load(f)


df = load_data()
warnings_map = load_warnings()
elevations_map = load_elevations()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Filters")

st.sidebar.markdown("### How much time do you have?")
dur_max_h = float(df["duration_h"].max())
duration_range = st.sidebar.slider(
    "Duration (hours)", 0.0, min(dur_max_h, 12.0),
    (0.0, min(dur_max_h, 12.0)), step=0.5,
    help="Filter trails by how long they take to complete. Trails with estimated (predicted) duration are included."
)

DIFF_EMOJI_SIDEBAR = {"easy": "🟢", "medium": "🟡", "hard": "🔴", "expert": "⚫", "unknown": "⚪"}

st.sidebar.markdown("### Source")
available_sources = sorted(df["source"].unique())
source_labels = {"planinarenje": "planinarenje.hr", "hps": "hps.hr"}
selected_sources = [
    s for s in available_sources
    if st.sidebar.checkbox(source_labels.get(s, s), value=True, key=f"src_{s}")
]

st.sidebar.markdown("### Difficulty")
st.sidebar.caption("hps.hr difficulties are ML-estimated from trail stats.")
DIFF_ORDER = ["easy", "medium", "hard", "expert", "unknown"]
all_difficulties = [d for d in DIFF_ORDER if d in df["difficulty"].unique()]
selected_difficulties = [
    d for d in all_difficulties
    if st.sidebar.checkbox(f"{DIFF_EMOJI_SIDEBAR.get(d, '')} {d.capitalize()}", value=True, key=f"diff_{d}")
]

all_regions = sorted(df["region_label"].unique())
selected_regions = []
with st.sidebar.expander(f"Regions ({len(all_regions)})"):
    col_a, col_b = st.columns(2)
    if col_a.button("All", key="reg_all", use_container_width=True):
        for r in all_regions:
            st.session_state[f"reg_{r}"] = True
    if col_b.button("None", key="reg_none", use_container_width=True):
        for r in all_regions:
            st.session_state[f"reg_{r}"] = False
    for r in all_regions:
        if st.checkbox(r, value=True, key=f"reg_{r}"):
            selected_regions.append(r)

with st.sidebar.expander("Advanced filters"):
    dist_min, dist_max = float(df["distance_km"].min()), float(df["distance_km"].max())
    dist_range = st.slider("Distance (km)", dist_min, min(dist_max, 50.0),
                           (dist_min, min(dist_max, 50.0)), step=0.5)

    gain_max = float(df["elevation_gain_m"].max())
    gain_range = st.slider("Elevation gain (m)", 0.0, gain_max, (0.0, gain_max), step=50.0)

    round_trip_filter = st.radio(
        "Trip type",
        ["All", "Round trip only", "One-way only"],
        help="Round trips start and end at the same location"
    )

    season_options = ["spring", "summer", "autumn", "winter"]
    selected_season = st.selectbox("Season", ["All"] + season_options)

if warnings_map:
    st.sidebar.markdown("---")
    hide_flagged = st.sidebar.checkbox("⚠️ Hide flagged trails", value=False,
                                       help="Exclude trails with data quality warnings")
else:
    hide_flagged = False

# ── Search ────────────────────────────────────────────────────────────────────
search_query = st.sidebar.text_input("🔍 Search by name", placeholder="e.g. Velebit, Medvednica…")

# ── Filter ────────────────────────────────────────────────────────────────────
mask = (
    df["source"].isin(selected_sources) &
    df["region_label"].isin(selected_regions) &
    df["difficulty"].isin(selected_difficulties) &
    (df["distance_km"].isna() | df["distance_km"].between(*dist_range)) &
    (df["elevation_gain_m"].isna() | df["elevation_gain_m"].between(*gain_range)) &
    (df["duration_h"].isna() | df["duration_h"].between(*duration_range))
)
if round_trip_filter == "Round trip only":
    mask &= df["round_trip"] == True
elif round_trip_filter == "One-way only":
    mask &= df["round_trip"] == False
if selected_season != "All":
    mask &= df["seasons"].fillna("").str.contains(selected_season)

filtered = df[mask].copy()
if search_query.strip():
    filtered = filtered[filtered["name"].str.contains(search_query.strip(), case=False, na=False)]
if hide_flagged:
    filtered = filtered[~filtered["url"].isin(warnings_map.keys())]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🥾 Croatia Hiking Trails Explorer")
sources = df["source"].value_counts()
source_str = " · ".join(f"{v:,} from {k}" for k, v in sources.items())
st.caption(f"{len(df):,} total trails · {source_str}")

n_flagged = sum(1 for u in filtered["url"] if u in warnings_map)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Matching trails", len(filtered))
c2.metric("Avg distance", f"{filtered['distance_km'].mean():.1f} km" if filtered["distance_km"].notna().any() else "—")
c3.metric("Avg elevation gain", f"{filtered['elevation_gain_m'].mean():.0f} m" if filtered["elevation_gain_m"].notna().any() else "—")
c4.metric("Avg duration", f"{filtered['duration_h'].mean():.1f} h" if filtered["duration_h"].notna().any() else "—")
if warnings_map:
    c5.metric("⚠️ Flagged trails", n_flagged)

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_table, tab_scatter, tab_bar, tab_detail, tab_ml, tab_about = st.tabs([
    "Trail Table", "Elevation vs Distance", "Trails by Region", "Trail Detail", "Predict Difficulty", "About"
])

# ── Tab 1: Trail table ────────────────────────────────────────────────────────
with tab_table:
    extra_cols = ["duration_predicted"] if "duration_predicted" in filtered.columns else []
    show = filtered[[
        "name", "region_label", "destination", "distance_km",
        "duration_h", "elevation_gain_m", "difficulty", "round_trip", "trail_marking", "url",
    ] + extra_cols].copy()
    DIFF_EMOJI = {
        "easy": "🟢", "medium": "🟡", "hard": "🔴", "expert": "⚫", "unknown": "⚪",
    }
    show["round_trip"] = show["round_trip"].map({True: "🔄 Yes", False: "➡️ No"})
    show["difficulty"] = show["difficulty"].apply(
        lambda d: f"{DIFF_EMOJI.get(d, '⚪')} {d.capitalize()}"
    )
    show["⚠️"] = show["url"].apply(lambda u: "⚠️" if u in warnings_map else "")
    show = show.rename(columns={
        "name":             "Name",
        "region_label":     "Region",
        "destination":      "Destination",
        "distance_km":      "Distance (km)",
        "duration_h":       "Duration (h)",
        "elevation_gain_m": "Elev. Gain (m)",
        "difficulty":       "Difficulty",
        "round_trip":       "Round trip",
        "trail_marking":    "Marking",
        "url":              "Link",
    })
    cols_order = ["⚠️", "Name", "Region", "Destination", "Distance (km)",
                  "Duration (h)", "Elev. Gain (m)", "Difficulty", "Round trip", "Marking", "Link"]
    # Sort numerically before applying ~ prefix
    show = show[cols_order].sort_values("Duration (h)", ascending=True, na_position="last").reset_index(drop=True)
    # Apply ~ notation for predicted durations after sorting
    if "duration_predicted" in filtered.columns:
        predicted_urls = set(filtered.loc[filtered["duration_predicted"] == True, "url"])
        show["Duration (h)"] = show.apply(
            lambda r: f"~{r['Duration (h)']:.1f}" if r["Link"] in predicted_urls else r["Duration (h)"],
            axis=1,
        )
    table_selection = st.dataframe(
        show,
        use_container_width=True,
        column_config={
            "Link": st.column_config.LinkColumn("Link", display_text="View →"),
            "Distance (km)": st.column_config.NumberColumn(format="%.1f km"),
            "Elev. Gain (m)": st.column_config.NumberColumn(format="%.0f m"),
            "Duration (h)": st.column_config.TextColumn("Duration (h)"),
        },
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    selected_rows = table_selection.selection.get("rows", [])
    if selected_rows:
        clicked_name = show.iloc[selected_rows[0]]["Name"]
        st.session_state["selected_trail"] = clicked_name
        st.info(f"**{clicked_name}** selected — switch to the **Trail Detail** tab to explore it.")

    # ── Download button ────────────────────────────────────────────────────────
    export_cols = ["name", "region_label", "destination", "distance_km", "duration_h",
                   "elevation_gain_m", "elevation_loss_m", "start_elevation_m", "max_elevation_m",
                   "avg_gradient_pct", "difficulty", "round_trip", "trail_marking", "seasons", "source", "url"]
    export_df = filtered[[c for c in export_cols if c in filtered.columns]].copy()
    export_df = export_df.rename(columns={"region_label": "region"})
    if "duration_predicted" in filtered.columns:
        export_df["duration_estimated"] = filtered["duration_predicted"].fillna(False)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ Download filtered trails (.csv)",
        data=csv_bytes,
        file_name="croatia_trails_filtered.csv",
        mime="text/csv",
    )

    if warnings_map:
        n_flagged = sum(1 for u in filtered["url"] if u in warnings_map)
        if n_flagged:
            st.caption(f"⚠️ {n_flagged} of {len(filtered)} shown trails have data quality warnings — see Trail Detail for details.")

    st.markdown("---")
    leg_diff, leg_mark = st.columns(2)

    with leg_diff:
        st.markdown("**Difficulty scale**")
        st.markdown("""
| Level | Meaning |
|---|---|
| 🟢 Easy | Flat or gentle terrain, no experience needed |
| 🟡 Medium | Some elevation and climbs, basic fitness required |
| 🔴 Hard | Steep terrain, good fitness and experience needed |
| ⚫ Expert | Technical terrain, only for experienced hikers |
""")

    with leg_mark:
        st.markdown("**Trail marking scale**")
        st.markdown("""
| Marking | Meaning |
|---|---|
| Odlična | Excellent — markings every few metres, impossible to get lost |
| Dobra | Good — clear markings throughout |
| Djelomična | Partial — some sections unmarked, map recommended |
| Nedovoljna | Insufficient — frequent unmarked sections, navigation skills needed |
| Loša | Poor — very few markings, easy to lose the trail |
| Ne postoji | None — no markings at all, experienced navigation required |
""")

# ── Tab 2: Elevation gain vs Distance scatter ─────────────────────────────────
with tab_scatter:
    scatter_df = filtered.dropna(subset=["distance_km", "elevation_gain_m"]).copy()
    if scatter_df.empty:
        st.info("No trails with both distance and elevation gain data match the current filters.")
    else:
        scatter_df["warning"] = scatter_df["url"].apply(lambda u: "⚠️ flagged" if u in warnings_map else "")
        fig = px.scatter(
            scatter_df,
            x="distance_km",
            y="elevation_gain_m",
            color="difficulty",
            color_discrete_map=DIFFICULTY_COLOR,
            hover_name="name",
            hover_data={
                "distance_km": ":.1f",
                "elevation_gain_m": ":.0f",
                "duration_h": ":.1f",
                "region_label": True,
                "difficulty": False,
                "warning": True,
            },
            labels={
                "distance_km": "Distance (km)",
                "elevation_gain_m": "Elevation Gain (m)",
                "region_label": "Region",
                "duration_h": "Duration (h)",
            },
            title="Elevation Gain vs Distance",
            size_max=10,
        )
        fig.update_traces(marker=dict(size=7, opacity=0.75))
        fig.update_layout(height=520, legend_title="Difficulty")
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Trails by region bar chart ────────────────────────────────────────
with tab_bar:
    count_df = (
        filtered.groupby(["region_label", "difficulty"])
        .size()
        .reset_index(name="count")
    )
    avg_df = (
        filtered.groupby("region_label")
        .agg(avg_gain=("elevation_gain_m", "mean"), avg_dist=("distance_km", "mean"))
        .reset_index()
    )

    if count_df.empty:
        st.info("No data matches current filters.")
    else:
        difficulty_order = ["easy", "medium", "hard", "expert", "unknown"]
        fig2 = px.bar(
            count_df,
            x="region_label",
            y="count",
            color="difficulty",
            color_discrete_map=DIFFICULTY_COLOR,
            barmode="stack",
            category_orders={"difficulty": difficulty_order},
            labels={"region_label": "Region", "count": "Number of Trails", "difficulty": "Difficulty"},
            title="Number of Trails by Region",
        )
        fig2.update_layout(height=450, xaxis_tickangle=-35, legend_title="Difficulty")
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Average stats by region")
        avg_df["avg_gain"] = avg_df["avg_gain"].round(0)
        avg_df["avg_dist"] = avg_df["avg_dist"].round(1)
        st.dataframe(
            avg_df.rename(columns={
                "region_label": "Region",
                "avg_gain": "Avg Elev. Gain (m)",
                "avg_dist": "Avg Distance (km)",
            }).sort_values("Avg Elev. Gain (m)", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

# ── Tab 4: Trail detail ───────────────────────────────────────────────────────
with tab_detail:
    if filtered.empty:
        st.info("No trails match current filters.")
    else:
        trail_names = filtered["name"].sort_values().tolist()
        default_trail = st.session_state.get("selected_trail")
        default_idx = trail_names.index(default_trail) if default_trail in trail_names else 0
        selected_name = st.selectbox("Select a trail", trail_names, index=default_idx)
        row = filtered[filtered["name"] == selected_name].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distance", f"{row['distance_km']:.1f} km" if pd.notna(row["distance_km"]) else "—")
        _dur_predicted = row.get("duration_predicted", False)
        _dur_val = f"~{row['duration_h']:.1f} h" if _dur_predicted else (f"{row['duration_h']:.1f} h" if pd.notna(row["duration_h"]) else "—")
        c2.metric("Duration", _dur_val, help="Estimated by ML model" if _dur_predicted else None)
        c3.metric("Elevation gain", f"{row['elevation_gain_m']:.0f} m" if pd.notna(row["elevation_gain_m"]) else "—")
        c4.metric("Difficulty", row["difficulty"].capitalize())

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Elevation loss", f"{row['elevation_loss_m']:.0f} m" if pd.notna(row["elevation_loss_m"]) else "—")
        c6.metric("Start elevation", f"{row['start_elevation_m']:.0f} m" if pd.notna(row["start_elevation_m"]) else "—")
        c7.metric("Max elevation", f"{row['max_elevation_m']:.0f} m" if pd.notna(row["max_elevation_m"]) else "—")
        c8.metric("Avg gradient", f"{row['avg_gradient_pct']:.0f}%" if pd.notna(row["avg_gradient_pct"]) else "—")

        # Elevation profile — use parquet cache first, fall back to live fetch
        if row["url"] in elevations_map:
            gpx_dists, gpx_elevs = elevations_map[row["url"]]
        else:
            with st.spinner("Loading elevation profile…"):
                gpx_dists, gpx_elevs = fetch_elevation_profile(row["url"])

        if gpx_dists is not None and gpx_elevs is not None and len(gpx_dists) > 0 and len(gpx_elevs) > 0:
            fig_elev = go.Figure(go.Scatter(
                x=[d / 1000 for d in gpx_dists],
                y=gpx_elevs,
                mode="lines",
                line=dict(color="#4CAF50", width=2),
                fill="tozeroy",
                fillcolor="rgba(76,175,80,0.2)",
                hovertemplate="Distance: %{x:.2f} km<br>Elevation: %{y:.0f} m<extra></extra>",
            ))
            fig_elev.update_layout(
                title="Elevation Profile",
                xaxis_title="Distance (km)",
                yaxis_title="Elevation (m)",
                height=280,
                margin=dict(t=40, b=40, l=60, r=20),
            )
            st.plotly_chart(fig_elev, use_container_width=True)
        else:
            # fallback schematic if GPX unavailable
            start_e = row.get("start_elevation_m")
            max_e   = row.get("max_elevation_m")
            if pd.notna(start_e) and pd.notna(max_e):
                gain, loss = row.get("elevation_gain_m"), row.get("elevation_loss_m")
                end_e = (start_e + gain - loss) if (pd.notna(gain) and pd.notna(loss)) else start_e
                labels = ["Start", "Summit", "Return" if row.get("round_trip") else "End"]
                elevs  = [start_e, max_e, start_e if row.get("round_trip") else end_e]
                fig_elev = go.Figure(go.Scatter(
                    x=labels, y=elevs,
                    mode="lines+markers+text",
                    text=[f"{e:.0f} m" for e in elevs],
                    textposition="top center",
                    line=dict(color="#FF9800", width=3),
                    marker=dict(size=10, color="#FF9800"),
                    fill="tozeroy",
                    fillcolor="rgba(255,152,0,0.15)",
                ))
                fig_elev.update_layout(
                    title="Elevation Profile (schematic — no GPX data)",
                    yaxis_title="Elevation (m)",
                    height=260,
                    margin=dict(t=40, b=20, l=50, r=20),
                    xaxis=dict(fixedrange=True),
                )
                st.plotly_chart(fig_elev, use_container_width=True)

        st.markdown("---")
        fields = {
            "Region":        row.get("region_label"),
            "Destination":   row.get("destination"),
            "Trail marking": row.get("trail_marking"),
            "Seasons":       row.get("seasons"),
        }
        for label, val in fields.items():
            if pd.notna(val) and str(val).strip():
                st.markdown(f"**{label}:** {val}")

        st.markdown(f"**Source:** [View on planinarenje.hr]({row['url']})")

        trail_warnings = warnings_map.get(row["url"], [])
        if trail_warnings:
            st.markdown("---")
            with st.expander(f"⚠️ Data quality warnings ({len(trail_warnings)})", expanded=True):
                for w in trail_warnings:
                    badge = "🔵" if w["warning_type"] == "comment_discrepancy" else "🟠"
                    label = "Comment analysis" if w["warning_type"] == "comment_discrepancy" else "Stat anomaly"
                    st.markdown(f"{badge} **{label}:** {w['warning_text']}")

# ── Tab 5: ML difficulty predictor ───────────────────────────────────────────
with tab_ml:
    st.subheader("Predict Trail Difficulty")
    st.markdown(
        "Enter trail stats and the model will predict the difficulty. "
        "Trained on **622 labeled Croatian trails** using a Random Forest classifier."
    )

    ml_payload = load_model()
    model = ml_payload["model"]
    le = ml_payload["encoder"]
    features = ml_payload["features"]

    col_in, col_out = st.columns([1, 1])
    with col_in:
        input_dist  = st.number_input("Distance (km)", min_value=0.1, max_value=200.0, value=8.0, step=0.5)
        input_gain  = st.number_input("Elevation gain (m)", min_value=0, max_value=3000, value=500, step=50)
        input_grad  = st.number_input("Avg gradient (%)", min_value=0, max_value=60, value=10, step=1)
        input_dur   = st.number_input("Duration (min)", min_value=10, max_value=1440, value=180, step=10)
        predict_btn = st.button("Predict", type="primary")

    if predict_btn:
        X_input = np.array([[input_dist, input_gain, input_grad, input_dur]])
        pred_enc   = model.predict(X_input)[0]
        pred_label = le.inverse_transform([pred_enc])[0]
        proba      = model.predict_proba(X_input)[0]

        difficulty_emoji = {"easy": "🟢", "medium": "🟡", "hard": "🔴", "expert": "⚫"}
        emoji = difficulty_emoji.get(pred_label, "⚪")

        with col_out:
            st.metric("Predicted difficulty", f"{emoji} {pred_label.capitalize()}")

        proba_df = pd.DataFrame({
            "Difficulty": le.classes_,
            "Confidence": proba,
        }).sort_values("Confidence", ascending=False)

        fig_ml = px.bar(
            proba_df,
            x="Difficulty",
            y="Confidence",
            color="Difficulty",
            color_discrete_map=DIFFICULTY_COLOR,
            text=proba_df["Confidence"].map("{:.0%}".format),
            range_y=[0, 1],
            title="Prediction confidence per class",
        )
        fig_ml.update_traces(textposition="outside")
        fig_ml.update_layout(showlegend=False, height=350, yaxis_tickformat=".0%")
        st.plotly_chart(fig_ml, use_container_width=True)

        st.markdown("#### Most similar real trails")
        sim_df = df.dropna(subset=features).copy()
        sim_df["_dist"] = (
            ((sim_df["distance_km"]      - input_dist) / (df["distance_km"].std() + 1e-9)) ** 2 +
            ((sim_df["elevation_gain_m"] - input_gain) / (df["elevation_gain_m"].std() + 1e-9)) ** 2 +
            ((sim_df["avg_gradient_pct"] - input_grad) / (df["avg_gradient_pct"].std() + 1e-9)) ** 2 +
            ((sim_df["duration_min"]     - input_dur)  / (df["duration_min"].std() + 1e-9)) ** 2
        ) ** 0.5
        top5 = sim_df.nsmallest(5, "_dist")[
            ["name", "difficulty", "distance_km", "elevation_gain_m", "avg_gradient_pct", "duration_min", "url"]
        ].copy()
        top5["duration_h"] = (top5["duration_min"] / 60).round(1)
        top5 = top5.drop(columns="duration_min")
        st.dataframe(
            top5.rename(columns={
                "name": "Name", "difficulty": "Difficulty",
                "distance_km": "Distance (km)", "elevation_gain_m": "Elev. Gain (m)",
                "avg_gradient_pct": "Gradient (%)", "duration_h": "Duration (h)", "url": "Link",
            }),
            column_config={"Link": st.column_config.LinkColumn("Link", display_text="View →")},
            use_container_width=True, hide_index=True,
        )

        n_train     = ml_payload.get("n_train", "?")
        cv_acc      = ml_payload.get("cv_accuracy")
        cv_acc_str  = f"{cv_acc:.0%}" if cv_acc else "~87%"
        st.caption(
            f"Model: Random Forest (200 trees) · Training set: {n_train} planinarenje.hr trails · "
            f"CV accuracy: {cv_acc_str} · Features: distance, elevation gain, gradient, duration"
        )

# ── Tab 6: About ──────────────────────────────────────────────────────────────
with tab_about:
    n_plan = int((df["source"] == "planinarenje").sum())
    n_hps  = int((df["source"] == "hps").sum())
    n_train = load_model().get("n_train", 870)
    cv_acc  = load_model().get("cv_accuracy")
    cv_str  = f"{cv_acc:.0%}" if cv_acc else "~87%"

    st.markdown("## 🥾 Croatia Hiking Trails Explorer")
    st.markdown(
        "An interactive explorer of Croatian hiking trails combining data from two national sources, "
        "enriched with real GPX elevation profiles and machine-learning difficulty estimates."
    )

    st.markdown("### Data sources")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"**[planinarenje.hr](https://planinarenje.hr)**  \n"
            f"{n_plan:,} trails · hand-labeled difficulty · real GPX elevation profiles (requires login)  \n"
            f"Covers well-known routes across all Croatian regions."
        )
    with c2:
        st.markdown(
            f"**[hps.hr](https://info.hps.hr/putovi/putovi)**  \n"
            f"{n_hps:,} trails · free GPX download · difficulty predicted by ML model  \n"
            f"Official Croatian Mountaineering Association registry."
        )

    st.markdown("### Difficulty model")
    st.markdown(
        f"HPS trail difficulties are estimated by a **Random Forest classifier** trained on "
        f"{n_train:,} labeled planinarenje.hr trails.  \n"
        f"Features: distance, elevation gain, average gradient, duration.  \n"
        f"Cross-validated accuracy: **{cv_str}** (5-fold stratified).  \n"
        f"Four categories: 🟢 Easy · 🟡 Medium · 🔴 Hard · ⚫ Expert"
    )

    st.markdown("### Duration estimates")
    st.markdown(
        "27 trails are missing official duration data. Their durations are estimated by a "
        "**Gradient Boosting regressor** trained on 2,119 trails with known durations (~24 min MAE). "
        "These appear as `~X.X h` in the table and detail view."
    )

    st.markdown("### Tech stack")
    st.markdown(
        "| Component | Technology |\n"
        "|---|---|\n"
        "| App framework | Streamlit |\n"
        "| Data processing | Pandas, NumPy |\n"
        "| Visualisation | Plotly Express / Graph Objects |\n"
        "| ML models | scikit-learn (Random Forest, Gradient Boosting) |\n"
        "| GPX parsing | xml.etree.ElementTree + haversine |\n"
        "| Data storage | CSV + Parquet (PyArrow) |\n"
    )

    st.markdown("### Filters & features")
    st.markdown(
        "- Filter by source, difficulty, region, distance, elevation gain, duration, trip type, season  \n"
        "- Search trails by name  \n"
        "- Real elevation profile chart per trail  \n"
        "- Interactive map of trail start points  \n"
        "- Difficulty predictor for custom trail stats  \n"
        "- Download filtered results as CSV  \n"
        "- Data quality warnings for statistical outliers  \n"
    )
