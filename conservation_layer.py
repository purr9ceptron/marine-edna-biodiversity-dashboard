"""
Part 2: Conservation layer built on top of the eDNA abundance table / Part 1 taxonomy output.

What it does:
  1. Separates species-level rows from genus-or-higher unresolved rows
     (genus-only taxa cannot receive a species-level IUCN Red List status).
  2. Looks up IUCN Red List status by scientific name with synonym resolution:
       - Uses a local IUCN CSV export if supplied (--iucn-csv)
       - Uses the official IUCN Red List API (v4, or v3 fallback) when IUCN_API_TOKEN is provided
       - Falls back to GBIF Backbone Taxonomy (synonym resolution) + GBIF IUCN Red List Category
       - Labels unmatched species as "Not Evaluated" (NE) and caches lookups locally
  3. Applies an explicit, documented IUCN weighting scheme (LC=1 up to CR=5).
  4. Computes per-sample conservation metrics using presence/absence (not raw read counts).
  5. Groups samples by site (optional sample->site CSV; defaults to one site per sample),
     ranks sites by conservation priority, and flags single-site threatened species.

Run:
  python conservation_layer.py
  python conservation_layer.py --iucn-token YOUR_TOKEN --site-map sites.csv
"""
import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ASV_FILE = "ESI22.COI.FilteredMergedASVtable.csv"
OUT_DIR = "results"
CACHE_FILE = "iucn_status_cache.csv"

# =====================================================================
# Conservation weighting scheme & written rationale
# =====================================================================
# Ordinal extinction-risk scale matching the implementation plan (LC=1 to CR=5):
#   CR (Critically Endangered) = 5  | Highest immediate extinction risk
#   EN (Endangered)            = 4  | Very high extinction risk
#   VU (Vulnerable)            = 3  | High extinction risk
#   NT (Near Threatened)       = 2  | Close to qualifying for a threatened category
#   LC (Least Concern)         = 1  | Baseline evaluated species present
#   DD (Data Deficient)        = 0  | Insufficient data; do not inflate or penalize score
#   NE (Not Evaluated)         = 0  | Unassessed (common in marine invertebrates)
#   GENUS_ONLY                 = 0  | Unresolved below genus; cannot assign species status
#
# Rationale:
#   - Each step up in threat severity adds +1 weight so threatened taxa drive site priority:
#     a site with 5 Endangered species scores 20, outranking a site with 10 Least Concern
#     species (score = 10) even though raw richness is lower.
#   - NE and DD receive weight 0 so unassessed benthic invertebrates do not mask true
#     conservation hotspots while still being counted in total species richness.
IUCN_WEIGHTS = {
    "CR": 5,
    "EN": 4,
    "VU": 3,
    "NT": 2,
    "LC": 1,
    "DD": 0,
    "NE": 0,
    "GENUS_ONLY": 0,
}

IUCN_LABELS = {
    "CR": "Critically Endangered",
    "EN": "Endangered",
    "VU": "Vulnerable",
    "NT": "Near Threatened",
    "LC": "Least Concern",
    "DD": "Data Deficient",
    "NE": "Not Evaluated",
    "GENUS_ONLY": "Not Applicable (Genus-only)",
}

WEIGHT_RATIONALE = (
    "Ordinal extinction-risk weights (LC=1, NT=2, VU=3, EN=4, CR=5; DD/NE/Genus-only=0). "
    "Threatened species carry 3x–5x the weight of Least Concern taxa, so 5 Endangered species "
    "(score 20) outscore 10 Least Concern species (score 10). Unassessed marine taxa (NE/DD) "
    "receive 0 weight so missing IUCN coverage does not distort habitat rankings."
)

THREATENED_CODES = {"CR", "EN", "VU"}
VALID_CODES = set(IUCN_WEIGHTS.keys()) - {"GENUS_ONLY"}
CATEGORY_ALIASES = {
    "CRITICALLY ENDANGERED": "CR",
    "CRITICALLY_ENDANGERED": "CR",
    "ENDANGERED": "EN",
    "VULNERABLE": "VU",
    "NEAR THREATENED": "NT",
    "NEAR_THREATENED": "NT",
    "LEAST CONCERN": "LC",
    "LEAST_CONCERN": "LC",
    "DATA DEFICIENT": "DD",
    "DATA_DEFICIENT": "DD",
    "NOT EVALUATED": "NE",
    "NOT_EVALUATED": "NE",
    "LR/CD": "NT",
    "LR/NT": "NT",
    "LR/LC": "LC",
}

CRYPTIC_SUFFIX = re.compile(r"^(CMC\d+|\d+)$", re.IGNORECASE)
UNRESOLVED_SPECIES = re.compile(r"\b(sp|cf|aff)\.|BOLD:", re.IGNORECASE)


def normalize_iucn_code(raw_code):
    """Map raw IUCN category strings/aliases to standard codes (CR/EN/VU/NT/LC/DD/NE)."""
    if raw_code is None or (isinstance(raw_code, float) and pd.isna(raw_code)):
        return "NE"
    text = str(raw_code).strip().upper()
    if text in VALID_CODES:
        return text
    return CATEGORY_ALIASES.get(text, "NE")


def parse_taxon_name(raw_taxon):
    """
    Clean an ASV taxon name into (display_name, query_binomial, resolution).

    - Genus-only / placeholder names (e.g. 'Henricia_sp._BOLD:AAB3569') return
      resolution='genus_only' and query_binomial=None because they cannot get a
      species-level IUCN status.
    - Cryptic clade suffixes like '_CMC04' or '_2' are stripped from query_binomial
      so 'Terebellides_stroemii_CMC04' matches 'Terebellides stroemii' in IUCN/GBIF.
    """
    display = str(raw_taxon).replace("_", " ").strip()
    if UNRESOLVED_SPECIES.search(display):
        return display, None, "genus_only"
    parts = display.split()
    if len(parts) < 2:
        return display, None, "genus_only"
    if len(parts) > 2 and CRYPTIC_SUFFIX.match(parts[-1]):
        parts = parts[:-1]
    return display, " ".join(parts[:2]), "species"


def _make_session():
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "marine-edna-conservation-layer/1.0"})
    return session


# =====================================================================
# STEP 1: Abundance table with species vs. genus-only separation
# =====================================================================
def prepare_abundance_table(asv_file=ASV_FILE):
    """
    Aggregate ASV read counts by taxon across all Sample.* columns and label each row
    as either 'species' or 'genus_only' (separate row type per Part 2 step 1).
    """
    df = pd.read_csv(asv_file)
    sample_cols = [c for c in df.columns if c.startswith("Sample.")]
    grouped = df.groupby("Species", as_index=False)[sample_cols].sum()

    parsed = [parse_taxon_name(s) for s in grouped["Species"]]
    meta = pd.DataFrame({
        "raw_taxon": grouped["Species"],
        "taxon": [p[0] for p in parsed],
        "canonical_name": [p[1] for p in parsed],
        "taxonomic_resolution": [p[2] for p in parsed],
    })
    meta["row_type"] = meta["taxonomic_resolution"].map({
        "species": "species",
        "genus_only": "genus_or_higher",
    })
    abundance = pd.concat([meta, grouped[sample_cols]], axis=1)
    return abundance, sample_cols


# =====================================================================
# STEP 2: IUCN Red List status lookup + synonym handling
# =====================================================================
def _lookup_iucn_official(session, binomial, token):
    """
    Query the official IUCN Red List API (v4 with Bearer token, falling back to v3)
    including synonym handling. Returns None if unavailable/error.
    """
    genus, species = binomial.split(" ", 1)
    # Try IUCN Red List API v4
    try:
        r = session.get(
            "https://api.iucnredlist.org/api/v4/taxa/scientific_name",
            params={"genus_name": genus, "species_name": species},
            headers={"Authorization": f"Bearer {token}"},
            timeout=12,
        )
        if r.status_code == 200:
            data = r.json()
            taxon = data.get("taxon") or {}
            assessments = data.get("assessments") or []
            latest = next((a for a in assessments if a.get("latest")), assessments[0] if assessments else None)
            code = normalize_iucn_code(latest.get("red_list_category_code") if latest else None)
            matched = taxon.get("scientific_name") or binomial
            tax_status = "SYNONYM" if matched.lower() != binomial.lower() else "ACCEPTED"
            return {
                "matched_name": matched,
                "taxonomic_status": tax_status,
                "iucn_category": code,
                "source": "IUCN API v4",
                "iucn_taxon_id": str(taxon.get("sis_id", "")),
            }
        if r.status_code == 404:
            return {
                "matched_name": binomial,
                "taxonomic_status": "NOT_FOUND",
                "iucn_category": "NE",
                "source": "IUCN API v4",
                "iucn_taxon_id": "",
            }
    except requests.RequestException:
        pass

    # Try IUCN Red List API v3
    try:
        r = session.get(
            f"https://apiv3.iucnredlist.org/api/v3/species/{requests.utils.quote(binomial)}",
            params={"token": token},
            timeout=12,
        )
        if r.status_code == 200:
            res = r.json().get("result") or []
            if res:
                rec = res[0]
                return {
                    "matched_name": rec.get("scientific_name") or binomial,
                    "taxonomic_status": "ACCEPTED",
                    "iucn_category": normalize_iucn_code(rec.get("category")),
                    "source": "IUCN API v3",
                    "iucn_taxon_id": str(rec.get("taxonid", "")),
                }
        # Synonym lookup in v3
        rs = session.get(
            f"https://apiv3.iucnredlist.org/api/v3/species/synonym/{requests.utils.quote(binomial)}",
            params={"token": token},
            timeout=12,
        )
        if rs.status_code == 200:
            sres = rs.json().get("result") or []
            if sres:
                accepted = sres[0].get("accepted_name")
                if accepted:
                    ra = session.get(
                        f"https://apiv3.iucnredlist.org/api/v3/species/{requests.utils.quote(accepted)}",
                        params={"token": token},
                        timeout=12,
                    )
                    if ra.status_code == 200 and (ra.json().get("result") or []):
                        rec = ra.json()["result"][0]
                        return {
                            "matched_name": accepted,
                            "taxonomic_status": "SYNONYM",
                            "iucn_category": normalize_iucn_code(rec.get("category")),
                            "source": "IUCN API v3",
                            "iucn_taxon_id": str(rec.get("taxonid", "")),
                        }
    except requests.RequestException:
        pass
    return None


def _lookup_gbif_iucn(session, binomial):
    """
    Resolve scientific name + synonyms via GBIF Backbone Taxonomy and fetch its
    IUCN Red List category from GBIF's open endpoint.
    """
    try:
        m = session.get(
            "https://api.gbif.org/v1/species/match",
            params={"name": binomial, "strict": "false"},
            timeout=12,
        )
        m.raise_for_status()
        match = m.json()
        key = match.get("acceptedUsageKey") or match.get("usageKey")
        matched_name = match.get("species") or match.get("canonicalName") or binomial
        tax_status = match.get("status") or "UNMATCHED"
        if not key or match.get("matchType") == "NONE":
            return {
                "matched_name": binomial,
                "taxonomic_status": "UNMATCHED",
                "iucn_category": "NE",
                "source": "GBIF IUCN",
                "iucn_taxon_id": "",
            }

        # Check accepted usage key (and fallback to original usageKey if synonym differs)
        keys_to_try = [key]
        if match.get("usageKey") and match.get("usageKey") != key:
            keys_to_try.append(match["usageKey"])

        for k in keys_to_try:
            r = session.get(f"https://api.gbif.org/v1/species/{k}/iucnRedListCategory", timeout=12)
            if r.status_code == 200:
                payload = r.json()
                code = normalize_iucn_code(payload.get("code") or payload.get("category"))
                return {
                    "matched_name": matched_name,
                    "taxonomic_status": tax_status,
                    "iucn_category": code,
                    "source": "GBIF IUCN",
                    "iucn_taxon_id": str(payload.get("iucnTaxonID", "")),
                }

        return {
            "matched_name": matched_name,
            "taxonomic_status": tax_status,
            "iucn_category": "NE",
            "source": "GBIF IUCN",
            "iucn_taxon_id": "",
        }
    except Exception:
        return {
            "matched_name": binomial,
            "taxonomic_status": "LOOKUP_FAILED",
            "iucn_category": "NE",
            "source": "Fallback NE",
            "iucn_taxon_id": "",
        }


def _load_local_iucn_csv(path):
    """Load a user-supplied IUCN CSV (expects scientific name + category columns)."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    name_col = next(
        (cols[k] for k in ("scientific_name", "scientificname", "species", "taxon", "canonical_name") if k in cols),
        None,
    )
    cat_col = next(
        (cols[k] for k in ("iucn_category", "category", "redlistcategory", "code", "status") if k in cols),
        None,
    )
    if not name_col or not cat_col:
        raise ValueError(f"Could not find scientific name and IUCN category columns in {path}")
    mapping = {}
    for _, row in df.iterrows():
        sp = str(row[name_col]).replace("_", " ").strip()
        mapping[sp.lower()] = normalize_iucn_code(row[cat_col])
    return mapping


def resolve_iucn_statuses(
    abundance,
    cache_path=os.path.join(OUT_DIR, CACHE_FILE),
    iucn_token=None,
    iucn_csv=None,
    force_refresh=False,
):
    """
    Resolve IUCN Red List statuses for all taxa in `abundance`, using local cache,
    optional CSV, official IUCN API (if token provided), and GBIF IUCN fallback.
    """
    token = iucn_token or os.environ.get("IUCN_API_TOKEN") or None
    local_map = _load_local_iucn_csv(iucn_csv) if iucn_csv else None

    cached = {}
    if not force_refresh and cache_path and os.path.exists(cache_path):
        cdf = pd.read_csv(cache_path)
        for _, row in cdf.iterrows():
            key = str(row["canonical_name"]) if pd.notna(row["canonical_name"]) else ""
            if key:
                cached[key] = row.to_dict()

    species_rows = abundance[abundance["taxonomic_resolution"] == "species"]
    unique_binomials = sorted({b for b in species_rows["canonical_name"].dropna().unique() if b})
    to_query = [b for b in unique_binomials if b not in cached or force_refresh or (token and not str(cached[b].get("source", "")).startswith("IUCN API"))]

    if local_map is not None:
        for b in unique_binomials:
            code = local_map.get(b.lower(), "NE")
            cached[b] = {
                "canonical_name": b,
                "matched_name": b,
                "taxonomic_status": "LOCAL_CSV",
                "iucn_category": code,
                "source": "Local IUCN CSV",
                "iucn_taxon_id": "",
            }
    elif to_query:
        session = _make_session()

        def query_one(binomial):
            if token:
                res = _lookup_iucn_official(session, binomial, token)
                if res is not None:
                    return {"canonical_name": binomial, **res}
            res = _lookup_gbif_iucn(session, binomial)
            time.sleep(0.05)
            return {"canonical_name": binomial, **res}

        print(f"Resolving IUCN status for {len(to_query)} species...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            for item in ex.map(query_one, to_query):
                cached[item["canonical_name"]] = item

    # Persist cache for unique binomials
    if cache_path and cached:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        pd.DataFrame(sorted(cached.values(), key=lambda r: r["canonical_name"])).to_csv(cache_path, index=False)

    records = []
    for _, row in abundance[["raw_taxon", "taxon", "canonical_name", "taxonomic_resolution", "row_type"]].iterrows():
        if row["taxonomic_resolution"] != "species" or pd.isna(row["canonical_name"]):
            code = "GENUS_ONLY"
            matched = row["taxon"]
            tax_status = "GENUS_ONLY"
            source = "Unresolved below genus"
            taxon_id = ""
        else:
            info = cached.get(row["canonical_name"], {})
            code = normalize_iucn_code(info.get("iucn_category"))
            matched = info.get("matched_name", row["canonical_name"])
            tax_status = info.get("taxonomic_status", "UNMATCHED")
            source = info.get("source", "Fallback NE")
            taxon_id = info.get("iucn_taxon_id", "")
            if pd.isna(taxon_id):
                taxon_id = ""

        records.append({
            "raw_taxon": row["raw_taxon"],
            "taxon": row["taxon"],
            "canonical_name": row["canonical_name"] if pd.notna(row["canonical_name"]) else "",
            "matched_name": matched,
            "taxonomic_status": tax_status,
            "taxonomic_resolution": row["taxonomic_resolution"],
            "row_type": row["row_type"],
            "iucn_category": code,
            "iucn_label": IUCN_LABELS.get(code, "Not Evaluated"),
            "is_threatened": code in THREATENED_CODES,
            "conservation_weight": IUCN_WEIGHTS.get(code, 0),
            "source": source,
            "iucn_taxon_id": str(taxon_id),
        })

    return pd.DataFrame(records)


# =====================================================================
# STEP 4-5: Per-sample & per-site conservation outputs (presence/absence)
# =====================================================================
def load_site_mapping(sample_cols, site_map_path=None, site_map_df=None):
    """
    Map each Sample.* column to a site name.
    When no mapping is provided, each sample is treated as its own sampling station/site.
    """
    mapping = {s: s for s in sample_cols}
    df = site_map_df
    if df is None and site_map_path and os.path.exists(site_map_path):
        df = pd.read_csv(site_map_path)
    if df is not None and not df.empty:
        cols = {c.lower().strip(): c for c in df.columns}
        s_col = next((cols[k] for k in ("sample", "sample_id", "sample_name") if k in cols), None)
        site_col = next((cols[k] for k in ("site", "site_id", "site_name", "location", "station") if k in cols), None)
        if not s_col or not site_col:
            raise ValueError("Site mapping CSV must have 'sample' and 'site' columns.")
        for _, row in df.iterrows():
            samp = str(row[s_col]).strip()
            if samp in mapping and pd.notna(row[site_col]) and str(row[site_col]).strip():
                mapping[samp] = str(row[site_col]).strip()
    return mapping


def compute_conservation_outputs(abundance, status_df, sample_cols, site_map=None):
    """
    Compute presence/absence per-sample scores, per-site ranked conservation table,
    and species site-occupancy / single-site threatened species list.
    """
    if site_map is None:
        site_map = {s: s for s in sample_cols}

    merged = status_df.merge(abundance[["raw_taxon"] + sample_cols], on="raw_taxon", how="left")
    sp_mask = merged["row_type"] == "species"
    gen_mask = merged["row_type"] != "species"

    # Presence/absence matrix (reads > 0 -> 1, else 0)
    pa = (merged[sample_cols] > 0).astype(int)

    # Collapse cryptic clades sharing the same canonical biological species?
    # Keep distinct ASVs/taxa for richness/occupancy or aggregate presence by canonical_name
    # so e.g. Terebellides_stroemii_CMC01 & CMC04 are counted once if both are same species.
    sp_pa = pa.loc[sp_mask].copy()
    sp_meta = merged.loc[sp_mask, ["canonical_name", "iucn_category", "conservation_weight", "is_threatened"]].copy()
    sp_pa["canonical_name"] = sp_meta["canonical_name"].values
    sp_by_species = sp_pa.groupby("canonical_name", as_index=True).max()
    sp_info = sp_meta.drop_duplicates("canonical_name").set_index("canonical_name").loc[sp_by_species.index]

    # Per-sample calculations (Step 4)
    sample_rows = []
    for s in sample_cols:
        total_reads = int(merged[s].sum())
        present_species = sp_by_species.index[sp_by_species[s] > 0].tolist()
        genus_only_present = int((pa.loc[gen_mask, s] > 0).sum())
        cats = sp_info.loc[present_species, "iucn_category"] if present_species else pd.Series(dtype=str)
        weights = sp_info.loc[present_species, "conservation_weight"] if present_species else pd.Series(dtype=int)
        threatened = [sp for sp in present_species if sp_info.at[sp, "is_threatened"]]

        cr_n = int((cats == "CR").sum())
        en_n = int((cats == "EN").sum())
        vu_n = int((cats == "VU").sum())
        nt_n = int((cats == "NT").sum())
        lc_n = int((cats == "LC").sum())
        ne_dd_n = int(cats.isin(["NE", "DD"]).sum())
        thr_n = cr_n + en_n + vu_n
        score = int(weights.sum()) if len(weights) else 0
        richness = len(present_species)

        if total_reads == 0:
            state = "No DNA detected"
        elif thr_n > 0:
            state = "Threatened species detected"
        else:
            state = "Evaluated (no threatened)"

        sample_rows.append({
            "Sample": s,
            "Site": site_map.get(s, s),
            "Total_Reads": total_reads,
            "Species_Richness": richness,
            "Genus_Only_Taxa": genus_only_present,
            "Threatened_Species_Count": thr_n,
            "CR": cr_n,
            "EN": en_n,
            "VU": vu_n,
            "NT": nt_n,
            "LC": lc_n,
            "NE_DD": ne_dd_n,
            "Conservation_Score": score,
            "Mean_Weight_Per_Species": round(score / richness, 3) if richness else 0.0,
            "Threatened_Species": ", ".join(sorted(threatened)),
            "Status": state,
        })

    sample_df = pd.DataFrame(sample_rows)

    # Per-site calculations (Step 5)
    site_to_samples = {}
    for s in sample_cols:
        site_to_samples.setdefault(site_map.get(s, s), []).append(s)

    site_presence = pd.DataFrame(index=sp_by_species.index)
    site_genus_presence = pd.DataFrame(index=merged.loc[gen_mask, "taxon"].values)
    for site, cols in site_to_samples.items():
        site_presence[site] = (sp_by_species[cols].max(axis=1) > 0).astype(int)
        if len(site_genus_presence):
            site_genus_presence[site] = (pa.loc[gen_mask, cols].max(axis=1).values > 0).astype(int)

    # Species occupancy across active sites (sites with at least 1 species or DNA read)
    site_read_totals = {site: int(merged[cols].sum().sum()) for site, cols in site_to_samples.items()}
    active_sites = [site for site, tot in site_read_totals.items() if tot > 0]

    occ_rows = []
    for sp in sp_by_species.index:
        present_sites = [site for site in active_sites if site_presence.at[sp, site] > 0]
        n_sites = len(present_sites)
        code = sp_info.at[sp, "iucn_category"]
        is_thr = bool(sp_info.at[sp, "is_threatened"])
        occ_rows.append({
            "species": sp,
            "iucn_category": code,
            "iucn_label": IUCN_LABELS.get(code, "Not Evaluated"),
            "conservation_weight": int(sp_info.at[sp, "conservation_weight"]),
            "is_threatened": is_thr,
            "n_sites_detected": n_sites,
            "is_single_site": n_sites == 1,
            "is_single_site_threatened": (n_sites == 1) and is_thr,
            "sites_detected": ", ".join(sorted(present_sites)),
        })

    occupancy_df = pd.DataFrame(occ_rows).sort_values(
        ["is_single_site_threatened", "is_threatened", "conservation_weight", "n_sites_detected", "species"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)

    single_site_threatened_df = occupancy_df[occupancy_df["is_single_site_threatened"]].reset_index(drop=True)
    single_site_species_set = set(occupancy_df.loc[occupancy_df["is_single_site"], "species"])
    single_site_thr_set = set(single_site_threatened_df["species"])

    site_rows = []
    for site, cols in site_to_samples.items():
        tot_reads = site_read_totals[site]
        active_sample_n = int((merged[cols].sum(axis=0) > 0).sum())
        present_species = site_presence.index[site_presence[site] > 0].tolist()
        cats = sp_info.loc[present_species, "iucn_category"] if present_species else pd.Series(dtype=str)
        weights = sp_info.loc[present_species, "conservation_weight"] if present_species else pd.Series(dtype=int)
        threatened = sorted(sp for sp in present_species if sp_info.at[sp, "is_threatened"])
        ss_all = sorted(sp for sp in present_species if sp in single_site_species_set)
        ss_thr = sorted(sp for sp in present_species if sp in single_site_thr_set)
        genus_n = int(site_genus_presence[site].sum()) if len(site_genus_presence) else 0

        cr_n = int((cats == "CR").sum())
        en_n = int((cats == "EN").sum())
        vu_n = int((cats == "VU").sum())
        nt_n = int((cats == "NT").sum())
        lc_n = int((cats == "LC").sum())
        ne_dd_n = int(cats.isin(["NE", "DD"]).sum())
        thr_n = cr_n + en_n + vu_n
        score = int(weights.sum()) if len(weights) else 0
        richness = len(present_species)

        site_rows.append({
            "Site": site,
            "Samples": len(cols),
            "Active_Samples": active_sample_n,
            "Total_Reads": tot_reads,
            "Species_Richness": richness,
            "Genus_Only_Taxa": genus_n,
            "Conservation_Score": score,
            "Threatened_Species_Count": thr_n,
            "CR": cr_n,
            "EN": en_n,
            "VU": vu_n,
            "NT": nt_n,
            "LC": lc_n,
            "NE_DD": ne_dd_n,
            "Single_Site_Species": len(ss_all),
            "Single_Site_Threatened": len(ss_thr),
            "Threatened_Species": ", ".join(threatened),
            "Single_Site_Threatened_List": ", ".join(ss_thr),
            "Status": "No DNA detected" if tot_reads == 0 else ("Priority (Threatened)" if thr_n > 0 else "Evaluated"),
        })

    site_df = pd.DataFrame(site_rows).sort_values(
        ["Conservation_Score", "Threatened_Species_Count", "Single_Site_Threatened", "Species_Richness", "Site"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    site_df.insert(0, "Priority_Rank", range(1, len(site_df) + 1))

    return sample_df, site_df, occupancy_df, single_site_threatened_df


def run_conservation_pipeline(
    asv_file=ASV_FILE,
    out_dir=OUT_DIR,
    iucn_token=None,
    iucn_csv=None,
    site_map_path=None,
    site_map_df=None,
    force_refresh=False,
):
    """Run the full Part 2 conservation layer and save all CSV outputs to `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    abundance, sample_cols = prepare_abundance_table(asv_file)
    status_df = resolve_iucn_statuses(
        abundance,
        cache_path=os.path.join(out_dir, CACHE_FILE),
        iucn_token=iucn_token,
        iucn_csv=iucn_csv,
        force_refresh=force_refresh,
    )
    site_map = load_site_mapping(sample_cols, site_map_path=site_map_path, site_map_df=site_map_df)
    sample_df, site_df, occupancy_df, ss_thr_df = compute_conservation_outputs(
        abundance, status_df, sample_cols, site_map=site_map
    )

    abundance.to_csv(os.path.join(out_dir, "abundance_by_taxon.csv"), index=False)
    status_df.to_csv(os.path.join(out_dir, "species_iucn_status.csv"), index=False)
    sample_df.to_csv(os.path.join(out_dir, "sample_conservation_scores.csv"), index=False)
    site_df.to_csv(os.path.join(out_dir, "site_conservation_ranking.csv"), index=False)
    occupancy_df.to_csv(os.path.join(out_dir, "species_site_occupancy.csv"), index=False)
    ss_thr_df.to_csv(os.path.join(out_dir, "single_site_threatened_species.csv"), index=False)

    return {
        "abundance": abundance,
        "status": status_df,
        "samples": sample_df,
        "sites": site_df,
        "occupancy": occupancy_df,
        "single_site_threatened": ss_thr_df,
    }


def main():
    ap = argparse.ArgumentParser(description="Part 2: Marine eDNA conservation layer")
    ap.add_argument("--asv", default=ASV_FILE)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--iucn-token", default=None)
    ap.add_argument("--iucn-csv", default=None)
    ap.add_argument("--site-map", default=None)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    out = run_conservation_pipeline(
        asv_file=args.asv,
        out_dir=args.out,
        iucn_token=args.iucn_token,
        iucn_csv=args.iucn_csv,
        site_map_path=args.site_map,
        force_refresh=args.refresh,
    )

    print("=== IUCN Status Breakdown (by unique ASV taxon row) ===")
    print(out["status"]["iucn_category"].value_counts().to_string())
    print("\n=== Top 10 Conservation Priority Sites ===")
    cols = ["Priority_Rank", "Site", "Conservation_Score", "Threatened_Species_Count", "Species_Richness", "Threatened_Species"]
    print(out["sites"][cols].head(10).to_string(index=False))
    print("\n=== Single-Site Threatened Species ===")
    if out["single_site_threatened"].empty:
        print("None (all threatened species appeared at >= 2 sites)")
    else:
        print(out["single_site_threatened"][["species", "iucn_category", "sites_detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
