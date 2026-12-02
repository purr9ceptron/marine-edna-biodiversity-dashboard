"""Taxonomy section for the Streamlit dashboard. Needs the files made by edna_taxonomy_pipeline.py in ./results"""
import os

import joblib
import pandas as pd
import streamlit as st

from edna_taxonomy_pipeline import MIN_READ_LEN, classify_sequences

RESULTS_DIR = "results"
ASV_FILE = "ESI22.COI.FilteredMergedASVtable.csv"
RANK_CHOICES = ["phylum", "class", "order", "family", "genus"]


def _path(name):
    return os.path.join(RESULTS_DIR, name)


@st.cache_resource
def _load_bundle():
    return joblib.load(_path("taxonomy_model.joblib"))


def _clean_sequence(text):
    """Accepts raw DNA or FASTA; returns an uppercase sequence string."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith(">")]
    return "".join(lines).upper().replace(" ", "")


def show_taxonomy_section(asv_file=ASV_FILE):
    st.header("Taxonomy: hierarchical species-to-genus classifier")
    if not os.path.exists(_path("taxonomy_model.joblib")):
        st.info("Run `python edna_taxonomy_pipeline.py` first. It creates the `results` folder this section reads.")
        return

    # ---- 1. reference coverage
    cov = pd.read_csv(_path("reference_coverage.csv"))
    missing = pd.read_csv(_path("missing_species.csv"))["species_not_usable"].tolist()
    c1, c2, c3 = st.columns(3)
    c1.metric("Species with reference sequences", len(cov))
    c2.metric("Species with no usable sequences", len(missing))
    c3.metric("Reference sequences used", int(cov["n_sequences"].sum()))
    with st.expander("Species without usable reference sequences (cannot be classified)"):
        st.write(", ".join(missing) if missing else "None")

    # ---- 2. how well does it work
    st.subheader("How well does the classifier work?")
    if os.path.exists(_path("results.png")):
        st.image(_path("results.png"))
    seen = pd.read_csv(_path("seen_species_results.csv"))
    unseen = pd.read_csv(_path("unseen_species_results.csv"))
    base = pd.read_csv(_path("baselines.csv"))
    t1, t2, t3 = st.tabs(["Known species", "Species hidden from training", "Baselines"])
    t1.dataframe(seen.round(3), use_container_width=True)
    t2.dataframe(unseen.round(3), use_container_width=True)
    t2.caption("Hidden species cannot be named correctly, so the best outcome is a correct fallback "
               "(genus or higher). 'Match check' also requires the read's k-mers to match the reference.")
    t3.dataframe(base.round(3), use_container_width=True)

    # ---- 3. taxonomic composition of the detected reads
    st.subheader("Taxonomic composition of detected reads")
    tax = pd.read_csv(_path("reference_taxonomy.csv"))
    asv = pd.read_csv(asv_file)
    sample_cols = [c for c in asv.columns if c.startswith("Sample.")]
    left, right = st.columns(2)
    rank = left.selectbox("Group reads by:", RANK_CHOICES, index=1)
    which = right.selectbox("Sample:", ["All samples"] + sample_cols)
    reads = asv[sample_cols].sum(axis=1) if which == "All samples" else asv[which]
    per_species = (pd.DataFrame({"species": asv["Species"].str.replace("_", " "), "reads": reads})
                   .groupby("species", as_index=False)["reads"].sum())
    merged = per_species.merge(tax[["species", rank]], on="species", how="left")
    merged[rank] = merged[rank].fillna("not in reference / unknown")
    comp = merged.groupby(rank)["reads"].sum().sort_values(ascending=False).head(15)
    if comp.sum() == 0:
        st.warning("No reads in this sample.")
    else:
        st.bar_chart(comp)

    # ---- 4. try the classifier on a pasted sequence
    st.subheader("Try the classifier")
    text = st.text_area("Paste a COI DNA sequence (raw or FASTA):", height=120)
    thr = st.slider("Confidence threshold", 0.5, 0.95, 0.8, 0.05, key="tax_thr")
    if st.button("Classify") and text.strip():
        seq = _clean_sequence(text)
        if len(seq) < MIN_READ_LEN or set(seq) - set("ACGT"):
            st.error(f"Need at least {MIN_READ_LEN} bases, using only A, C, G and T.")
        else:
            out = classify_sequences([seq], _load_bundle(), thr)
            row = out.iloc[0]
            if row["assigned_rank"] == "unresolved":
                st.warning("Unresolved: this sequence does not match the reference well enough.")
            else:
                st.success(f"Assigned at **{row['assigned_rank']}** level: **{row['taxon']}** "
                           f"(confidence {row['confidence']:.2f})")
            st.caption(f"Closest species: {row['best_species']} "
                       f"({row['best_species_share']:.0%} of bootstrap votes)")