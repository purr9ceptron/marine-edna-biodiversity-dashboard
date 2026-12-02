import pandas as pd
import streamlit as st

from clustering import cluster_samples
from conservation_view import VL_THEME_CONFIG, show_conservation_section
from taxonomy_view import show_taxonomy_section

ASV_FILE = "ESI22.COI.FilteredMergedASVtable.csv"
BIO_FILE = "ESI22_COI_biodiversity_results.csv"

st.set_page_config(page_title="Marine eDNA Biodiversity & Conservation", layout="wide")
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&display=swap');
    .stApp { background: linear-gradient(180deg, #123A45 0%, #0B2027 45%, #071418 100%); }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: #E8DCC4; }
    [data-testid="stMetricValue"] { color: #6ECEBB; }
    [data-testid="stMetricLabel"] { color: #9FB8B4; }
    [data-testid="stMetric"] { background: rgba(255,255,255,0.04);
        border: 1px solid rgba(110,206,187,0.25); border-radius: 10px; padding: 16px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    results = pd.read_csv(BIO_FILE)
    asv = pd.read_csv(ASV_FILE)
    sample_cols = [c for c in asv.columns if c.startswith("Sample.")]
    results["Total Reads"] = results["Sample"].map(asv[sample_cols].sum(axis=0).to_dict()).fillna(0).astype(int)

    by_species = asv.groupby("Species")[sample_cols].sum()
    species_summary = pd.DataFrame({
        "Species": by_species.index.str.replace("_", " "),
        "Samples Detected": (by_species > 0).sum(axis=1).values,
        "Total Reads": by_species.sum(axis=1).values,
    }).sort_values("Samples Detected", ascending=False).reset_index(drop=True)
    return results, asv, sample_cols, species_summary


df, asv, sample_cols, species_summary = load()
st.title("Marine eDNA Biodiversity & Conservation Dashboard")

# Samples with zero reads are treated separately: they may be failed samples or blanks.
empty = df["Richness"] == 0
default = float(round(df.loc[~empty, "Shannon Index"].quantile(0.25), 1))
threshold = st.slider(
    "Flag samples with Shannon index below:",
    0.0,
    3.0,
    default,
    0.1,
    help="Default = the lowest quarter of DNA-positive samples.",
)

df["Status"] = "OK"
df.loc[df["Shannon Index"] < threshold, "Status"] = "Low biodiversity"
df.loc[empty, "Status"] = "No DNA detected"
at_risk = df[df["Status"] == "Low biodiversity"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Water Samples", len(df))
c2.metric("Taxa Detected", asv["Species"].nunique())
c3.metric("Highest Richness Sample", df.loc[df["Richness"].idxmax(), "Sample"])
c4.metric("Low-Biodiversity Samples", len(at_risk))
c5.metric("No-DNA Samples", int(empty.sum()))

tab_cons, tab_bio, tab_tax, tab_data = st.tabs([
    "Conservation Priority (Part 2)",
    "Biodiversity & Community Charts",
    "Hierarchical Taxonomy (Part 1)",
    "Sample Explorer & Tables",
])

with tab_cons:
    show_conservation_section(asv_file=ASV_FILE)

with tab_bio:
    st.header("Biodiversity & Community Patterns Across All Samples")
    metric_choice = st.selectbox(
        "Select diversity index to profile across all 91 samples:",
        ["Shannon Index", "Richness", "Simpson Index"],
    )

    ranked_df = df.sort_values(metric_choice, ascending=False).reset_index(drop=True)
    ranked_df["Rank"] = ranked_df.index + 1

    layers = [{
        "mark": {"type": "bar", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
        "encoding": {
            "x": {"field": "Sample", "type": "nominal", "sort": ranked_df["Sample"].tolist(), "title": "Water Sample (ranked)"},
            "y": {"field": metric_choice, "type": "quantitative", "title": metric_choice},
            "color": {
                "field": "Status",
                "type": "nominal",
                "scale": {
                    "domain": ["OK", "Low biodiversity", "No DNA detected"],
                    "range": ["#6ECEBB", "#F26419", "#4B6068"],
                },
            },
            "tooltip": [
                {"field": "Rank", "type": "quantitative"},
                {"field": "Sample", "type": "nominal"},
                {"field": "Status", "type": "nominal"},
                {"field": "Richness", "type": "quantitative"},
                {"field": "Shannon Index", "type": "quantitative"},
                {"field": "Simpson Index", "type": "quantitative"},
                {"field": "Total Reads", "type": "quantitative"},
            ],
        },
    }]
    if metric_choice == "Shannon Index":
        layers.append({
            "mark": {"type": "rule", "color": "#E8DCC4", "strokeDash": [5, 4], "strokeWidth": 1.6},
            "encoding": {"y": {"datum": threshold}},
        })

    st.vega_lite_chart(ranked_df, {"height": 320, "config": VL_THEME_CONFIG, "layer": layers}, width="stretch")

    col_a, col_b = st.columns(2)
    active_df = df[~empty]

    with col_a:
        st.subheader("Richness vs. Shannon Diversity (Evenness)")
        ev_spec = {
            "height": 340,
            "config": VL_THEME_CONFIG,
            "params": [{"name": "grid", "select": "interval", "bind": "scales"}],
            "mark": {"type": "circle", "size": 90, "opacity": 0.86, "stroke": "#E8DCC4", "strokeWidth": 0.5},
            "encoding": {
                "x": {"field": "Richness", "type": "quantitative", "title": "Species Richness"},
                "y": {"field": "Shannon Index", "type": "quantitative", "title": "Shannon Index (H')"},
                "color": {
                    "field": "Status",
                    "type": "nominal",
                    "scale": {"domain": ["OK", "Low biodiversity"], "range": ["#6ECEBB", "#F26419"]},
                },
                "tooltip": [
                    {"field": "Sample", "type": "nominal"},
                    {"field": "Richness", "type": "quantitative"},
                    {"field": "Shannon Index", "type": "quantitative"},
                    {"field": "Simpson Index", "type": "quantitative"},
                    {"field": "Total Reads", "type": "quantitative"},
                ],
            },
        }
        st.vega_lite_chart(active_df, ev_spec, width="stretch")
        st.caption(
            "Samples with high richness but low Shannon index are dominated by a single abundant species."
        )

    with col_b:
        st.subheader("Species Occupancy vs. Total Reads")
        occ_spec = {
            "height": 340,
            "config": VL_THEME_CONFIG,
            "params": [{"name": "grid", "select": "interval", "bind": "scales"}],
            "mark": {"type": "circle", "size": 80, "opacity": 0.82, "color": "#6ECEBB", "stroke": "#E8DCC4", "strokeWidth": 0.4},
            "encoding": {
                "x": {"field": "Samples Detected", "type": "quantitative", "title": "Number of Samples Where Detected"},
                "y": {"field": "Total Reads", "type": "quantitative", "scale": {"type": "log"}, "title": "Total Reads (log scale)"},
                "tooltip": [
                    {"field": "Species", "type": "nominal"},
                    {"field": "Samples Detected", "type": "quantitative"},
                    {"field": "Total Reads", "type": "quantitative"},
                ],
            },
        }
        st.vega_lite_chart(species_summary, occ_spec, width="stretch")
        st.caption(
            "Shows why Part 2 uses presence/absence: a few species generate huge read spikes despite narrow occupancy."
        )

    st.subheader("Community Composition Clustering (PCA of Relative Abundances)")
    k_clusters = st.slider("Number of community clusters (k):", 2, 7, 4, 1)
    pca_df, cluster_top, sil = cluster_samples(ASV_FILE, k=k_clusters)
    pca_df = pca_df.merge(df[["Sample", "Richness", "Shannon Index", "Status"]], on="Sample", how="left")
    pca_df["Cluster"] = pca_df["Cluster"].astype(str)

    left_c, right_c = st.columns([2, 1])
    with left_c:
        pca_spec = {
            "height": 350,
            "config": VL_THEME_CONFIG,
            "params": [{"name": "grid", "select": "interval", "bind": "scales"}],
            "mark": {"type": "circle", "size": 105, "opacity": 0.9, "stroke": "#071418", "strokeWidth": 0.6},
            "encoding": {
                "x": {"field": "PC1", "type": "quantitative", "title": "Principal Component 1"},
                "y": {"field": "PC2", "type": "quantitative", "title": "Principal Component 2"},
                "color": {"field": "Cluster", "type": "nominal", "title": "Community Cluster"},
                "tooltip": [
                    {"field": "Sample", "type": "nominal"},
                    {"field": "Cluster", "type": "nominal"},
                    {"field": "Richness", "type": "quantitative"},
                    {"field": "Shannon Index", "type": "quantitative"},
                    {"field": "Status", "type": "nominal"},
                ],
            },
        }
        st.vega_lite_chart(pca_df, pca_spec, width="stretch")
    with right_c:
        st.metric("Silhouette Score", f"{sil:.3f}")
        cluster_tbl = pd.DataFrame([
            {"Cluster": cid, "Top Indicator Species": spp.replace("_", " ")}
            for cid, spp in sorted(cluster_top.items())
        ])
        st.dataframe(cluster_tbl, width="stretch", hide_index=True)

with tab_tax:
    show_taxonomy_section()

with tab_data:
    st.subheader("Inspect a Single Sample")
    chosen = st.selectbox("Choose a sample:", df["Sample"])
    st.dataframe(df[df["Sample"] == chosen], width="stretch", hide_index=True)

    sample_taxa = (
        asv.groupby("Species")[chosen]
        .sum()
        .loc[lambda s: s > 0]
        .sort_values(ascending=False)
        .reset_index()
    )
    sample_taxa.columns = ["Species", "Reads"]
    sample_taxa["Species"] = sample_taxa["Species"].str.replace("_", " ")
    if sample_taxa.empty:
        st.info("No DNA reads detected in this sample.")
    else:
        st.dataframe(sample_taxa, width="stretch", hide_index=True)

    st.subheader("Flagged Low-Biodiversity Samples")
    st.dataframe(at_risk, width="stretch", hide_index=True)
    st.caption(
        "Samples with no DNA detected may be failed sequencing runs or controls, "
        "so they are listed separately rather than flagged as low biodiversity."
    )

    st.subheader("All Samples Biodiversity Results")
    st.dataframe(df, width="stretch", hide_index=True)
