"""Generating meaningful biodiversity and conservation summary charts."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = "ESI22_COI_biodiversity_results.csv"
CONSERVATION_SITES = os.path.join("results", "site_conservation_ranking.csv")
CHARTS = {
    "Richness": ("Species Richness Across All Samples", "Number of species"),
    "Shannon Index": ("Shannon Diversity Across All Samples", "Shannon index (H')"),
    "Simpson Index": ("Simpson Diversity Across All Samples", "Simpson index (1 - D)"),
}


def make_chart(df, column, title, ylabel, filename):
    """Plot all samples ranked from highest to lowest alongside a distribution histogram."""
    active = df[df["Richness"] > 0].copy()
    empty_count = int((df["Richness"] == 0).sum())
    ranked = df.sort_values(column, ascending=False).reset_index(drop=True)
    median_val = float(active[column].median()) if len(active) else 0.0
    q25_val = float(active[column].quantile(0.25)) if len(active) else 0.0

    fig, (ax_rank, ax_hist) = plt.subplots(
        1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    fig.patch.set_facecolor("#0B2027")

    for ax in (ax_rank, ax_hist):
        ax.set_facecolor("#0B2027")
        ax.tick_params(colors="#E8DCC4")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#365963")

    colors = np.where(
        ranked["Richness"] == 0,
        "#4B6068",
        np.where(ranked[column] < q25_val, "#F26419", "#6ECEBB"),
    )
    ax_rank.bar(np.arange(len(ranked)), ranked[column], color=colors, width=0.85)
    ax_rank.axhline(median_val, color="#E8DCC4", linestyle="--", linewidth=1.1, label=f"Active median ({median_val:.2f})")
    ax_rank.axhline(q25_val, color="#F26419", linestyle=":", linewidth=1.2, label=f"25th pct ({q25_val:.2f})")
    ax_rank.set_title(f"{title} (n={len(ranked)}, {empty_count} no-DNA)", color="#E8DCC4", fontsize=11)
    ax_rank.set_xlabel("Samples (ranked highest to lowest)", color="#E8DCC4")
    ax_rank.set_ylabel(ylabel, color="#E8DCC4")
    ax_rank.legend(facecolor="#123A45", edgecolor="#365963", labelcolor="#E8DCC4", fontsize=8)

    if len(active):
        ax_hist.hist(active[column], bins=14, color="#6ECEBB", edgecolor="#0B2027", alpha=0.9)
        ax_hist.axvline(median_val, color="#E8DCC4", linestyle="--", linewidth=1.1)
        ax_hist.axvline(q25_val, color="#F26419", linestyle=":", linewidth=1.2)
    ax_hist.set_title("Distribution (DNA-positive samples)", color="#E8DCC4", fontsize=11)
    ax_hist.set_xlabel(ylabel, color="#E8DCC4")
    ax_hist.set_ylabel("Sample count", color="#E8DCC4")

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def make_conservation_chart(site_csv=CONSERVATION_SITES, filename=os.path.join("results", "conservation_summary.png")):
    """Plot Richness vs Conservation-Weighted Score across active sites."""
    if not os.path.exists(site_csv):
        return
    sites = pd.read_csv(site_csv)
    active = sites[sites["Total_Reads"] > 0].copy()
    if active.empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.patch.set_facecolor("#0B2027")
    ax.set_facecolor("#0B2027")
    ax.tick_params(colors="#E8DCC4")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#365963")

    thr = active["Threatened_Species_Count"] > 0
    ax.scatter(
        active.loc[~thr, "Species_Richness"],
        active.loc[~thr, "Conservation_Score"],
        color="#6ECEBB", alpha=0.75, s=65, label="Evaluated (no threatened spp.)",
    )
    ax.scatter(
        active.loc[thr, "Species_Richness"],
        active.loc[thr, "Conservation_Score"],
        color="#F26419", edgecolors="#E8DCC4", linewidth=1.0, s=130, label="Contains threatened spp. (CR/EN/VU)",
    )
    for _, row in active[thr].iterrows():
        ax.annotate(
            row["Site"],
            (row["Species_Richness"], row["Conservation_Score"]),
            textcoords="offset points", xytext=(6, 5), color="#E8DCC4", fontsize=8.5,
        )
    ax.set_title("Site Richness vs. Conservation-Weighted Score", color="#E8DCC4", fontsize=12)
    ax.set_xlabel("Species Richness (presence/absence)", color="#E8DCC4")
    ax.set_ylabel("Conservation-Weighted Score", color="#E8DCC4")
    ax.legend(facecolor="#123A45", edgecolor="#365963", labelcolor="#E8DCC4", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv(RESULTS)
    for col, (title, ylabel) in CHARTS.items():
        name = f"ESI22_COI_{col.split()[0].lower()}_results.png"
        make_chart(data, col, title, ylabel, name)
    make_conservation_chart()
