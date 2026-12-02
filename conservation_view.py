"""Conservation priority section (Part 2) for the Streamlit dashboard."""
import os

import pandas as pd
import streamlit as st

from conservation_layer import (
    ASV_FILE,
    IUCN_WEIGHTS,
    OUT_DIR,
    WEIGHT_RATIONALE,
    run_conservation_pipeline,
)

IUCN_COLORS = {
    "CR": "#D9383A",
    "EN": "#F26419",
    "VU": "#F6AE2D",
    "NT": "#7BC96F",
    "LC": "#6ECEBB",
    "DD": "#7A8B99",
    "NE": "#4B6068",
}

VL_THEME_CONFIG = {
    "background": "transparent",
    "axis": {
        "labelColor": "#E8DCC4",
        "titleColor": "#E8DCC4",
        "gridColor": "rgba(159, 184, 180, 0.14)",
        "domainColor": "#365963",
        "tickColor": "#365963",
    },
    "legend": {"labelColor": "#E8DCC4", "titleColor": "#E8DCC4"},
    "view": {"stroke": "transparent"},
}


def _path(out_dir, name):
    return os.path.join(out_dir, name)


@st.cache_data(show_spinner="Computing conservation metrics and IUCN lookups...")
def _load_or_run(asv_file, out_dir, iucn_token, site_map_bytes, refresh_nonce):
    site_map_df = None
    if site_map_bytes is not None:
        from io import BytesIO
        site_map_df = pd.read_csv(BytesIO(site_map_bytes))

    needed = [
        "species_iucn_status.csv",
        "sample_conservation_scores.csv",
        "site_conservation_ranking.csv",
        "species_site_occupancy.csv",
        "single_site_threatened_species.csv",
    ]
    all_exist = all(os.path.exists(_path(out_dir, f)) for f in needed)

    if not all_exist or iucn_token or site_map_df is not None or refresh_nonce > 0:
        return run_conservation_pipeline(
            asv_file=asv_file,
            out_dir=out_dir,
            iucn_token=iucn_token or None,
            site_map_df=site_map_df,
            force_refresh=bool(iucn_token) or refresh_nonce > 0,
        )

    return {
        "status": pd.read_csv(_path(out_dir, "species_iucn_status.csv")),
        "samples": pd.read_csv(_path(out_dir, "sample_conservation_scores.csv")),
        "sites": pd.read_csv(_path(out_dir, "site_conservation_ranking.csv")),
        "occupancy": pd.read_csv(_path(out_dir, "species_site_occupancy.csv")),
        "single_site_threatened": pd.read_csv(_path(out_dir, "single_site_threatened_species.csv")),
    }


def show_conservation_section(asv_file=ASV_FILE, out_dir=OUT_DIR):
    st.header("Conservation Layer: IUCN Red List & Site Prioritization")
    st.caption(
        "Scores are calculated from species presence/absence (not read counts, because eDNA read "
        "counts do not reliably reflect true biological abundance). Genus-only taxa are separated "
        "and excluded from species-level IUCN status."
    )

    with st.sidebar:
        st.subheader("Conservation Layer Options")
        iucn_token = st.text_input(
            "IUCN API token (optional)",
            type="password",
            help="Leave blank to use the cached GBIF/IUCN lookup. Paste a free IUCN Red List API token to query IUCN directly.",
        )
        site_upload = st.file_uploader(
            "Sample-to-Site mapping CSV (optional)",
            type=["csv"],
            help="CSV with 'sample' and 'site' columns. Without one, each water sample is treated as its own site.",
        )
        if "iucn_refresh_nonce" not in st.session_state:
            st.session_state["iucn_refresh_nonce"] = 0
        if st.button("Refresh IUCN lookups"):
            st.session_state["iucn_refresh_nonce"] += 1

    site_bytes = site_upload.getvalue() if site_upload is not None else None
    try:
        data = _load_or_run(
            asv_file,
            out_dir,
            iucn_token.strip(),
            site_bytes,
            st.session_state["iucn_refresh_nonce"],
        )
    except Exception as exc:
        st.error(f"Could not compute conservation layer: {exc}")
        return

    status_df = data["status"]
    site_df = data["sites"]
    occ_df = data["occupancy"]
    ss_thr_df = data["single_site_threatened"]

    active_sites = site_df[site_df["Total_Reads"] > 0].copy()
    species_rows = status_df[status_df["row_type"] == "species"]
    genus_rows = status_df[status_df["row_type"] != "species"]
    n_threatened_species = int(occ_df["is_threatened"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Sites", len(active_sites))
    c2.metric("Species-Level Taxa", len(species_rows))
    c3.metric("Genus-Only Taxa", len(genus_rows))
    c4.metric("Threatened Species (CR/EN/VU)", n_threatened_species)
    c5.metric("Single-Site Threatened", len(ss_thr_df))

    with st.expander("IUCN Weighting Scheme & Rationale"):
        weight_tbl = pd.DataFrame([
            {"Category": k, "Weight": v} for k, v in IUCN_WEIGHTS.items()
        ])
        left_w, right_w = st.columns([1, 2])
        left_w.dataframe(weight_tbl, width="stretch", hide_index=True)
        right_w.info(WEIGHT_RATIONALE)

    # ---- Meaningful Chart 1 & 2: Richness vs Conservation Score + Top Priority Sites
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Richness vs. Conservation-Weighted Score")
        scatter_spec = {
            "height": 360,
            "config": VL_THEME_CONFIG,
            "params": [{"name": "grid", "select": "interval", "bind": "scales"}],
            "mark": {"type": "circle", "opacity": 0.9, "stroke": "#E8DCC4", "strokeWidth": 0.7},
            "encoding": {
                "x": {"field": "Species_Richness", "type": "quantitative", "title": "Species Richness (Presence/Absence)"},
                "y": {"field": "Conservation_Score", "type": "quantitative", "title": "Conservation-Weighted Score"},
                "size": {
                    "field": "Threatened_Species_Count",
                    "type": "quantitative",
                    "scale": {"range": [85, 420]},
                    "legend": {"title": "Threatened Spp."},
                },
                "color": {
                    "field": "Status",
                    "type": "nominal",
                    "scale": {
                        "domain": ["Priority (Threatened)", "Evaluated"],
                        "range": ["#F26419", "#6ECEBB"],
                    },
                    "legend": {"title": "Site Status"},
                },
                "tooltip": [
                    {"field": "Priority_Rank", "type": "quantitative"},
                    {"field": "Site", "type": "nominal"},
                    {"field": "Conservation_Score", "type": "quantitative"},
                    {"field": "Species_Richness", "type": "quantitative"},
                    {"field": "Threatened_Species_Count", "type": "quantitative"},
                    {"field": "Threatened_Species", "type": "nominal"},
                    {"field": "Single_Site_Threatened", "type": "quantitative"},
                ],
            },
        }
        st.vega_lite_chart(active_sites.fillna(""), scatter_spec, width="stretch")
        st.caption(
            "Sites with threatened species (orange) score higher than sites with many Least Concern "
            "or unassessed species."
        )

    with col_right:
        st.subheader("Top Priority Sites by IUCN Composition")
        top_sites = active_sites[active_sites["Conservation_Score"] > 0].head(15)
        if top_sites.empty:
            st.info("No sites had evaluated IUCN species with positive weights.")
        else:
            melted = top_sites.melt(
                id_vars=["Site", "Priority_Rank", "Conservation_Score", "Species_Richness"],
                value_vars=["CR", "EN", "VU", "NT", "LC"],
                var_name="Category",
                value_name="Species_Count",
            )
            melted = melted[melted["Species_Count"] > 0]
            bars_spec = {
                "height": 360,
                "config": VL_THEME_CONFIG,
                "mark": {"type": "bar", "cornerRadiusEnd": 3},
                "encoding": {
                    "y": {"field": "Site", "type": "nominal", "sort": top_sites["Site"].tolist(), "title": None},
                    "x": {"field": "Species_Count", "type": "quantitative", "title": "Evaluated Species Count"},
                    "color": {
                        "field": "Category",
                        "type": "nominal",
                        "scale": {
                            "domain": ["CR", "EN", "VU", "NT", "LC"],
                            "range": [IUCN_COLORS[c] for c in ["CR", "EN", "VU", "NT", "LC"]],
                        },
                        "legend": {"title": "IUCN Status"},
                    },
                    "tooltip": [
                        {"field": "Priority_Rank", "type": "quantitative"},
                        {"field": "Site", "type": "nominal"},
                        {"field": "Category", "type": "nominal"},
                        {"field": "Species_Count", "type": "quantitative"},
                        {"field": "Conservation_Score", "type": "quantitative"},
                    ],
                },
            }
            st.vega_lite_chart(melted, bars_spec, width="stretch")
            st.caption("Stacked count of evaluated IUCN species across top conservation-ranked sites.")

    # ---- Ranked Table of Sites (Step 6)
    st.subheader("Ranked Table of Sites")
    show_only_scored = st.checkbox("Show only sites with Conservation Score > 0", value=False)
    display_sites = site_df[site_df["Conservation_Score"] > 0] if show_only_scored else site_df
    rank_cols = [
        "Priority_Rank",
        "Site",
        "Status",
        "Conservation_Score",
        "Threatened_Species_Count",
        "Single_Site_Threatened",
        "Species_Richness",
        "Genus_Only_Taxa",
        "CR",
        "EN",
        "VU",
        "NT",
        "LC",
        "NE_DD",
        "Threatened_Species",
        "Single_Site_Threatened_List",
    ]
    st.dataframe(display_sites[rank_cols], width="stretch", hide_index=True)

    # ---- Single-Site Threatened Species (Steps 5 & 6)
    st.subheader("Single-Site Threatened Species (Fragile Habitat Indicators)")
    if ss_thr_df.empty:
        st.info("No threatened species (CR, EN, VU) were restricted to a single site.")
    else:
        st.warning(
            f"{len(ss_thr_df)} threatened species were detected at only ONE site — strong indicators "
            "of localized or fragile habitat requiring conservation attention."
        )
        st.dataframe(
            ss_thr_df[["species", "iucn_category", "iucn_label", "conservation_weight", "sites_detected"]],
            width="stretch",
            hide_index=True,
        )

    # ---- Species IUCN Status & Occupancy Breakdown
    with st.expander("Species IUCN Status, Site Occupancy & Separated Genus-Only Taxa"):
        cat_counts = status_df["iucn_category"].value_counts().reset_index()
        cat_counts.columns = ["IUCN_Category", "Taxa_Count"]
        cat_spec = {
            "height": 240,
            "config": VL_THEME_CONFIG,
            "mark": {"type": "bar", "cornerRadiusEnd": 4},
            "encoding": {
                "x": {"field": "IUCN_Category", "type": "nominal", "sort": "-y", "title": "IUCN Category"},
                "y": {"field": "Taxa_Count", "type": "quantitative", "title": "Number of Taxa"},
                "color": {
                    "field": "IUCN_Category",
                    "type": "nominal",
                    "scale": {
                        "domain": list(IUCN_COLORS.keys()),
                        "range": list(IUCN_COLORS.values()),
                    },
                    "legend": None,
                },
                "tooltip": [
                    {"field": "IUCN_Category", "type": "nominal"},
                    {"field": "Taxa_Count", "type": "quantitative"},
                ],
            },
        }
        st.vega_lite_chart(cat_counts, cat_spec, width="stretch")

        t_eval, t_occ, t_gen = st.tabs([
            "Evaluated Species (IUCN matched)",
            "All Species Occupancy",
            "Genus-Only / Unresolved Taxa",
        ])
        eval_only = status_df[(status_df["row_type"] == "species") & (status_df["iucn_category"] != "NE")]
        t_eval.dataframe(
            eval_only[["taxon", "matched_name", "taxonomic_status", "iucn_category", "iucn_label", "conservation_weight", "source"]],
            width="stretch",
            hide_index=True,
        )
        t_occ.dataframe(occ_df, width="stretch", hide_index=True)
        t_gen.dataframe(
            genus_rows[["taxon", "row_type", "iucn_label", "source"]],
            width="stretch",
            hide_index=True,
        )
