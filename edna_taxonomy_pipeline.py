"""
eDNA taxonomy pipeline: hierarchical k-mer Naive Bayes classifier (species -> genus -> family ...)

What it does, in order:
  1. Reads the MIDORI2 reference FASTA and keeps only YOUR species
  2. Cleans sequences (ACGT only, minimum length, max sequences per species)
  3. Splits data: "seen" species (train/test) and "unseen" species (held out completely)
  4. Turns sequences into k-mer counts and trains Naive Bayes
  5. Bootstrap confidence (RDP-style) + fallback to the deepest rank above the threshold
     + a k-mer "match check" so unknown species are not forced onto a known one
  6. Evaluates against two baselines (plain Naive Bayes, 1-nearest-neighbour)
  7. Saves tables, a results figure and the trained model (results/taxonomy_model.joblib)
  8. (Optional) classifies real eDNA reads and writes a taxon count table

Run:   python edna_taxonomy_pipeline.py --fasta "C:\\edna\\uniq\\YOUR_FILE.fasta"
Needs: numpy pandas scipy scikit-learn matplotlib joblib
"""
import argparse
import os
import re
from collections import Counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sps
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

# =====================================================================
# SETTINGS: edit these
# =====================================================================
FASTA_PATH = r"C:\Users\sanja\Downloads\MIDORI2_GB274_RDP_sp\RDP_sp\uniq\MIDORI2_UNIQ_NUC_SP_GB274_CO1_RDP.fasta\MIDORI2_UNIQ_NUC_SP_GB274_CO1_RDP.fasta"   # the MIDORI2 CO1 UNIQ RDP file
SPECIES_FILE = "ESI22.COI.FilteredMergedASVtable.csv"     # your ASV table (or any csv/txt species list)
SPECIES_COLUMN = "Species"                                # column name if it is a csv
READS_FASTA = None                                        # real eDNA reads (FASTA/FASTQ), or None
OUT_DIR = "results"

K = 8                  # k-mer length (RDP uses 8). Try 6 if memory is a problem
ALPHA = 0.01           # Naive Bayes smoothing (small works better with k=8)
MAX_PER_SPECIES = 60   # keep at most this many sequences per species
MIN_PER_SPECIES = 1    # drop species with fewer sequences than this
MIN_FOR_TEST = 4       # species need this many sequences to also get seen-species test reads
MIN_LEN = 150          # minimum reference sequence length
MIN_READ_LEN = 80      # minimum eDNA read length
MODEL_FILE = "taxonomy_model.joblib"   # saved model used by the dashboard
UNSEEN_FRAC = 0.2      # share of species hidden from training
N_BOOT = 100           # bootstrap repeats
KEEP = 0.25            # share of k-mers kept in each bootstrap repeat
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
FINAL_THRESHOLD = 0.8  # used for the comparison chart and for real reads
SEED = 42

# deepest rank first; index from the END of the MIDORI lineage: -1 species, -2 genus, ...
RANKS = ["species", "genus", "family", "order", "class", "phylum"]
RANK_PREFIX = ("phylum_", "class_", "order_", "family_", "genus_", "species_")
PLACEHOLDER = re.compile(r"\b(sp|cf|aff)\.")


# =====================================================================
# STEP 1-2: read + clean the reference data
# =====================================================================
def tidy(name):
    """'Clydonella sawyeri_2201168' -> 'Clydonella sawyeri'.
    Names that MIDORI filled in for a missing rank ('order_Vannellidae') -> None."""
    name = re.sub(r"_\d+$", "", name.strip())
    if name.startswith(RANK_PREFIX):
        return None
    return name


def parse_lineage(header):
    parts = header.split("\t")[1].split(";")
    return {rank: tidy(name) for rank, name in zip(RANKS, reversed(parts))}


def load_species_list(path, column):
    if path.lower().endswith(".csv"):
        names = pd.read_csv(path)[column].dropna().astype(str)
    else:
        with open(path, encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
    return {str(n).replace("_", " ").strip() for n in names}


def load_reference(fasta_path, wanted):
    """Stream the (huge) FASTA once, keeping only wanted species."""
    per_species = Counter()
    records = []
    n_headers = 0

    def consider(header, seq_parts):
        species = tidy(header.rsplit(";", 1)[-1])
        if species is None or species not in wanted or PLACEHOLDER.search(species):
            return
        if per_species[species] >= MAX_PER_SPECIES:
            return
        seq = "".join(seq_parts).upper()
        if len(seq) < MIN_LEN or set(seq) - set("ACGT"):
            return
        per_species[species] += 1
        records.append({"seq": seq, **parse_lineage(header)})

    header, seq_parts = None, []
    with open(fasta_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    consider(header, seq_parts)
                header, seq_parts = line, []
                n_headers += 1
                if n_headers % 500000 == 0:
                    print(f"  ...read {n_headers:,} records, kept {len(records):,}")
            else:
                seq_parts.append(line)
        if header is not None:
            consider(header, seq_parts)

    df = pd.DataFrame(records)
    counts = df["species"].value_counts()
    keep = counts[counts >= MIN_PER_SPECIES].index
    missing = sorted(wanted - set(keep))
    print(f"Reference: {len(keep)} species, {int(counts[keep].sum()):,} sequences "
          f"(from {n_headers:,} records in the file)")
    print(f"Species from your list NOT usable (not found or too few sequences): {len(missing)}")
    return df[df["species"].isin(keep)].reset_index(drop=True), missing


# =====================================================================
# STEP 3: split into seen / unseen species
# =====================================================================
def choose_unseen_species(df, rng):
    """Hide whole species, but only ones whose family keeps >= 1 other species in training,
    so a fallback (genus if a relative remains, otherwise family) is actually possible."""
    info = df.drop_duplicates("species").set_index("species")
    n_seqs = df["species"].value_counts()
    family_left = info["family"].value_counts().to_dict()
    target = int(round(UNSEEN_FRAC * len(info)))
    unseen = []
    for sp in [str(s) for s in rng.permutation(list(info.index))]:
        if len(unseen) >= target:
            break
        fam = info.at[sp, "family"]
        if pd.notna(fam) and family_left.get(fam, 0) >= 2 and n_seqs[sp] >= MIN_FOR_TEST:
            unseen.append(sp)
            family_left[fam] -= 1
    return unseen


def split_seen(seen_df, rng):
    """Per species: ~30% of sequences become test reads (only if the species has enough)."""
    train_idx, test_idx = [], []
    for _, idx in seen_df.groupby("species").groups.items():
        idx = list(rng.permutation(list(idx)))
        if len(idx) < MIN_FOR_TEST:
            train_idx += idx
        else:
            n_test = max(1, int(round(0.3 * len(idx))))
            test_idx += idx[:n_test]
            train_idx += idx[n_test:]
    return seen_df.loc[train_idx].reset_index(drop=True), seen_df.loc[test_idx].reset_index(drop=True)


# =====================================================================
# STEP 5: bootstrap confidence + hierarchical decision
# =====================================================================
def build_groups(classes, info):
    """For each rank: which species belong to which group (a 0/1 matrix)."""
    groups = {}
    for rank in RANKS:
        labels = []
        for sp in classes:
            lab = sp if rank == "species" else info.at[sp, rank]
            labels.append(lab if pd.notna(lab) else f"?{sp}")   # unknown rank -> its own group
        names = sorted(set(labels))
        index = {n: i for i, n in enumerate(names)}
        G = np.zeros((len(classes), len(names)))
        for i, lab in enumerate(labels):
            G[i, index[lab]] = 1
        groups[rank] = (names, G)
    return groups


def thin(X, rng, keep):
    """Randomly keep a share of the k-mer counts (the bootstrap resample)."""
    Xb = X.copy()
    Xb.data = rng.binomial(Xb.data.astype(np.int64), keep)
    Xb.eliminate_zeros()
    return Xb


def bootstrap_votes(nb, X, rng):
    """Share of bootstrap repeats that vote for each species, per read."""
    votes = np.zeros((X.shape[0], len(nb.classes_)))
    rows = np.arange(X.shape[0])
    for _ in range(N_BOOT):
        pred = nb.predict(thin(X, rng, KEEP))
        votes[rows, np.searchsorted(nb.classes_, pred)] += 1
    return votes / N_BOOT


def rank_confidences(votes, groups):
    """Confidence at each rank = sum of votes of all species inside the group."""
    return {rank: (names, votes @ G) for rank, (names, G) in groups.items()}


def binarize(X):
    B = X.copy().tocsr()
    B.data = np.ones_like(B.data)
    return B


def build_unions(X, species_labels, classes, groups):
    """For every rank group: the set of k-mers seen in any training sequence of that group."""
    idx = np.searchsorted(classes, np.asarray(species_labels))
    Y = sps.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(len(classes), len(idx)))
    S = binarize(Y @ binarize(X))                       # species x k-mers (0/1)
    return {rank: binarize((sps.csr_matrix(G.T) @ S).tocsr()) for rank, (names, G) in groups.items()}


def containments(X, unions):
    """Share of a read's k-mers that also occur in each group (a 0-1 'how close is the best match')."""
    Xb = binarize(X)
    denom = np.maximum(np.asarray(Xb.sum(axis=1)).ravel(), 1)
    return {rank: (Xb @ U.T).toarray() / denom[:, None] for rank, U in unions.items()}


def decide(rank_conf, threshold, rank_cont=None, tau=None):
    """Per read: the deepest rank whose best group passes the vote threshold
    (and, if given, the minimum k-mer match tau[rank])."""
    n = next(iter(rank_conf.values()))[1].shape[0]
    out = []
    for i in range(n):
        for rank in RANKS:
            names, conf = rank_conf[rank]
            j = conf[i].argmax()
            ok = conf[i, j] >= threshold and not names[j].startswith("?")
            if ok and rank_cont is not None and tau is not None:
                ok = rank_cont[rank][i, j] >= tau.get(rank, 0.0)
            if ok:
                out.append((rank, names[j], float(conf[i, j])))
                break
        else:
            out.append(("unresolved", None, 0.0))
    return out


def calibrate_tau(parts, threshold):
    """Pick, for each rank, the minimum k-mer match that maximises (correct calls - wrong calls).
    parts = [(rank_conf, rank_cont, truth_records), ...] from seen-test reads and calibration-unseen reads."""
    tau = {}
    for rank in RANKS:
        cont_all, ok_all = [], []
        for rank_conf, rank_cont, truth in parts:
            names, conf = rank_conf[rank]
            rows = np.arange(conf.shape[0])
            j = conf.argmax(axis=1)
            valid = (conf[rows, j] >= threshold) & np.array([not names[x].startswith("?") for x in j])
            correct = np.array([pd.notna(t[rank]) and t[rank] == names[x] for t, x in zip(truth, j)])
            cont_all.append(rank_cont[rank][rows, j][valid])
            ok_all.append(correct[valid])
        cont, ok = np.concatenate(cont_all), np.concatenate(ok_all)
        if len(cont) == 0:
            tau[rank] = 0.0
            continue
        best_t, best_net = 0.0, -np.inf
        for t in np.concatenate([[0.0], np.unique(np.round(cont, 4))]):
            passed = cont >= t
            net = int(ok[passed].sum()) - int((~ok[passed]).sum())
            if net > best_net:
                best_t, best_net = float(t), net
        tau[rank] = best_t
    return tau


def make_bundle(df, tau):
    """Final model trained on ALL reference sequences. The dashboard loads this file."""
    vec = CountVectorizer(analyzer="char", ngram_range=(K, K), lowercase=False)
    X = vec.fit_transform(df["seq"])
    nb = MultinomialNB(alpha=ALPHA).fit(X, df["species"])
    info = df.drop_duplicates("species").set_index("species")
    groups = build_groups(list(nb.classes_), info)
    unions = build_unions(X, df["species"].values, nb.classes_, groups)
    nb.feature_log_prob_ = nb.feature_log_prob_.astype(np.float32)   # smaller file
    if hasattr(nb, "feature_count_"):
        del nb.feature_count_
    return {"vec": vec, "nb": nb, "groups": groups, "unions": unions, "tau": tau, "k": K}


def classify_sequences(seqs, bundle, threshold=FINAL_THRESHOLD, seed=SEED):
    """DNA strings -> one row each: assigned rank, taxon, confidence, best species + its share of votes."""
    rng = np.random.default_rng(seed)
    nb = bundle["nb"]
    X = bundle["vec"].transform([s.upper() for s in seqs])
    votes = bootstrap_votes(nb, X, rng)
    decisions = decide(rank_confidences(votes, bundle["groups"]), threshold,
                       containments(X, bundle["unions"]), bundle["tau"])
    known = np.asarray(X.sum(axis=1)).ravel()
    best = votes.argmax(axis=1)
    rows = []
    for i, (rank, label, conf) in enumerate(decisions):
        if known[i] < 10:                                   # almost no k-mer matches the reference
            rank, label, conf = "unresolved", None, 0.0
        rows.append({"assigned_rank": rank, "taxon": label, "confidence": round(conf, 3),
                     "best_species": nb.classes_[best[i]], "best_species_share": round(float(votes[i, best[i]]), 3)})
    return pd.DataFrame(rows)


# =====================================================================
# STEP 6: evaluation
# =====================================================================
def tally(decisions, truth_records):
    t = Counter()
    for (rank, label, _), truth in zip(decisions, truth_records):
        if rank == "unresolved":
            t["unresolved"] += 1
        elif pd.notna(truth[rank]) and truth[rank] == label:
            t["correct_" + rank] += 1
        else:
            t["wrong_" + rank] += 1
    return t


def summarize_seen(decisions, truth):
    t, n = tally(decisions, truth), len(decisions)
    assigned = sum(1 for d in decisions if d[0] == "species")
    correct = sum(v for k, v in t.items() if k.startswith("correct_"))
    wrong = sum(v for k, v in t.items() if k.startswith("wrong_"))
    return {
        "share_assigned_to_species": assigned / n,
        "accuracy_of_species_calls": t["correct_species"] / assigned if assigned else np.nan,
        "share_correct_any_rank": correct / n,
        "share_wrong": wrong / n,
        "share_unresolved": t["unresolved"] / n,
    }


def summarize_unseen(decisions, truth):
    t, n = tally(decisions, truth), len(decisions)
    correct = sum(v for k, v in t.items() if k.startswith("correct_"))
    wrong_higher = sum(v for k, v in t.items() if k.startswith("wrong_") and k != "wrong_species")
    return {
        "correct_fallback": correct / n,
        "wrong_species_named": t["wrong_species"] / n,
        "wrong_higher_rank": wrong_higher / n,
        "unresolved": t["unresolved"] / n,
    }


def genus_accuracy(pred_species, true_genus, species_to_genus):
    hits = [pd.notna(species_to_genus.get(p)) and species_to_genus.get(p) == g
            for p, g in zip(pred_species, true_genus)]
    return float(np.mean(hits))


# =====================================================================
# STEP 8: real eDNA reads
# =====================================================================
def read_reads(path):
    ids, seqs = [], []
    with open(path, encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "@":                                   # FASTQ: 4 lines per read
            lines = [l.strip() for l in f]
            for i in range(0, len(lines) - 3, 4):
                ids.append(lines[i][1:].split()[0]); seqs.append(lines[i + 1].upper())
        else:                                              # FASTA
            rid, parts = None, []
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if rid is not None:
                        ids.append(rid); seqs.append("".join(parts).upper())
                    rid, parts = line[1:].split()[0], []
                else:
                    parts.append(line)
            if rid is not None:
                ids.append(rid); seqs.append("".join(parts).upper())
    keep = [i for i, s in enumerate(seqs) if len(s) >= MIN_READ_LEN and not (set(s) - set("ACGT"))]
    print(f"Reads: kept {len(keep):,} of {len(seqs):,} (length and ACGT-only filter)")
    return [ids[i] for i in keep], [seqs[i] for i in keep]


def classify_reads(path, bundle, out_dir):
    ids, seqs = read_reads(path)
    table = classify_sequences(seqs, bundle, FINAL_THRESHOLD)
    table.insert(0, "read_id", ids)
    table.to_csv(os.path.join(out_dir, "read_assignments.csv"), index=False)
    counts = (table.groupby(["assigned_rank", "taxon"], dropna=False).size()
              .reset_index(name="n_reads").sort_values("n_reads", ascending=False))
    counts.to_csv(os.path.join(out_dir, "taxon_counts.csv"), index=False)
    print(counts.head(15).to_string(index=False))


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", default=FASTA_PATH)
    ap.add_argument("--species-file", default=SPECIES_FILE)
    ap.add_argument("--species-column", default=SPECIES_COLUMN)
    ap.add_argument("--reads", default=READS_FASTA)
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- steps 1-2: reference data
    wanted = load_species_list(args.species_file, args.species_column)
    print(f"Species in your list: {len(wanted)}")
    df, missing = load_reference(args.fasta, wanted)
    pd.Series(missing, name="species_not_usable").to_csv(os.path.join(args.out, "missing_species.csv"), index=False)
    df.drop(columns="seq").drop_duplicates("species").to_csv(os.path.join(args.out, "reference_taxonomy.csv"), index=False)

    # ---- step 3: seen / unseen split. Unseen species are halved: one half calibrates the
    #      k-mer match check, the other half is only used for the final test.
    unseen = choose_unseen_species(df, rng)
    half = len(unseen) // 2
    cal_unseen, test_unseen = unseen[:half], unseen[half:]
    seen_df = df[~df["species"].isin(unseen)].reset_index(drop=True)
    cal_df = df[df["species"].isin(cal_unseen)].reset_index(drop=True)
    unseen_df = df[df["species"].isin(test_unseen)].reset_index(drop=True)
    train_df, test_df = split_seen(seen_df, rng)
    if len(test_df) == 0:
        raise SystemExit("No species has enough sequences for a test set. Lower MIN_FOR_TEST.")
    cov = df.groupby("species").size().rename("n_sequences").reset_index()
    cov["role"] = np.where(cov["species"].isin(unseen), "held out (unseen-species test)",
                           np.where(cov["n_sequences"] >= MIN_FOR_TEST, "train + test", "train only (few sequences)"))
    cov.to_csv(os.path.join(args.out, "reference_coverage.csv"), index=False)
    print(f"Train: {len(train_df):,} seqs / {train_df.species.nunique()} species | Seen-test: {len(test_df):,} | "
          f"Unseen test: {len(unseen_df):,} seqs / {len(test_unseen)} species | Calibration-unseen: {len(cal_df):,}")

    # ---- step 4: features + models
    vec = CountVectorizer(analyzer="char", ngram_range=(K, K), lowercase=False)
    X_train = vec.fit_transform(train_df["seq"])
    X_test, X_cal, X_unseen = (vec.transform(d["seq"]) for d in (test_df, cal_df, unseen_df))
    nb = MultinomialNB(alpha=ALPHA).fit(X_train, train_df["species"])
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine", algorithm="brute").fit(X_train, train_df["species"])
    info = df.drop_duplicates("species").set_index("species")
    species_to_genus = info["genus"].to_dict()
    groups = build_groups(list(nb.classes_), info)
    unions = build_unions(X_train, train_df["species"].values, nb.classes_, groups)

    # ---- step 5: bootstrap votes + k-mer match per rank
    print("Running bootstrap confidence (this can take a few minutes)...")
    def prepare(X, d):
        return (rank_confidences(bootstrap_votes(nb, X, rng), groups), containments(X, unions),
                d[RANKS].to_dict("records"))
    seen_p = prepare(X_test, test_df)
    cal_p = prepare(X_cal, cal_df) if len(cal_df) else None
    unseen_p = prepare(X_unseen, unseen_df) if len(unseen_df) else None

    tau = calibrate_tau([seen_p] + ([cal_p] if cal_p else []), FINAL_THRESHOLD)
    print("Minimum k-mer match per rank (calibrated):", {r: round(t, 3) for r, t in tau.items()})
    joblib.dump(make_bundle(df, tau), os.path.join(args.out, MODEL_FILE), compress=3)

    # ---- step 6: evaluation (votes only vs votes + k-mer match check)
    seen_rows, unseen_rows = [], []
    for gated in (False, True):
        label = "votes + match check" if gated else "votes only"
        for thr in THRESHOLDS:
            args_ = (seen_p[0], thr, seen_p[1], tau) if gated else (seen_p[0], thr)
            seen_rows.append({"method": label, "threshold": thr, **summarize_seen(decide(*args_), seen_p[2])})
            if unseen_p:
                args_ = (unseen_p[0], thr, unseen_p[1], tau) if gated else (unseen_p[0], thr)
                unseen_rows.append({"method": label, "threshold": thr, **summarize_unseen(decide(*args_), unseen_p[2])})
    seen_tbl, unseen_tbl = pd.DataFrame(seen_rows), pd.DataFrame(unseen_rows)
    seen_tbl.to_csv(os.path.join(args.out, "seen_species_results.csv"), index=False)
    unseen_tbl.to_csv(os.path.join(args.out, "unseen_species_results.csv"), index=False)

    base = []
    for name, model in (("Naive Bayes (no fallback)", nb), ("1-nearest neighbour", knn)):
        p_seen = model.predict(X_test)
        row = {"method": name,
               "seen_species_acc": float(np.mean(p_seen == test_df["species"].values)),
               "seen_genus_acc": genus_accuracy(p_seen, test_df["genus"], species_to_genus)}
        if len(unseen_df):
            row["unseen_species_acc"] = 0.0   # impossible: the species was never in training
            row["unseen_genus_acc"] = genus_accuracy(model.predict(X_unseen), unseen_df["genus"], species_to_genus)
        base.append(row)
    base_tbl = pd.DataFrame(base)
    base_tbl.to_csv(os.path.join(args.out, "baselines.csv"), index=False)

    pd.set_option("display.width", 220)
    print("\n=== SEEN species ===\n", seen_tbl.round(3).to_string(index=False))
    if len(unseen_tbl):
        print("\n=== UNSEEN species (test half) ===\n", unseen_tbl.round(3).to_string(index=False))
    print("\n=== Baselines ===\n", base_tbl.round(3).to_string(index=False))

    # ---- step 7: figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for method, style in (("votes only", "--"), ("votes + match check", "-")):
        s = seen_tbl[seen_tbl["method"] == method]
        ax[0].plot(s["threshold"], s["share_assigned_to_species"], "o" + style, label=f"assigned to species ({method})")
        ax[0].plot(s["threshold"], s["share_correct_any_rank"], "^" + style, label=f"correct, any rank ({method})")
    ax[0].set_title("Seen species vs confidence threshold"); ax[0].set_xlabel("threshold")
    ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=7)
    if len(unseen_tbl):
        for method, style in (("votes only", "--"), ("votes + match check", "-")):
            u = unseen_tbl[unseen_tbl["method"] == method]
            ax[1].plot(u["threshold"], u["correct_fallback"], "o" + style, color="#54A24B", label=f"correct fallback ({method})")
            ax[1].plot(u["threshold"], u["wrong_species_named"], "s" + style, color="#E45756", label=f"wrong species named ({method})")
        ax[1].set_title("UNSEEN species vs confidence threshold"); ax[1].set_xlabel("threshold")
        ax[1].set_ylim(0, 1.02); ax[1].legend(fontsize=7)

        def at_final(method):
            u = unseen_tbl[unseen_tbl["method"] == method]
            return u.iloc[(u["threshold"] - FINAL_THRESHOLD).abs().argmin()]
        v, g = at_final("votes only"), at_final("votes + match check")
        labels = ["Naive Bayes\n(no fallback)", "1-NN", "Fallback\n(votes only)", "Fallback +\nmatch check"]
        cols = {"correct (genus or higher)": ("#54A24B", [0, 0, v["correct_fallback"], g["correct_fallback"]]),
                "wrong species named": ("#E45756", [1, 1, v["wrong_species_named"], g["wrong_species_named"]]),
                "wrong at higher rank": ("#F58518", [0, 0, v["wrong_higher_rank"], g["wrong_higher_rank"]]),
                "unresolved": ("#BBBBBB", [0, 0, v["unresolved"], g["unresolved"]])}
        bottom = np.zeros(4)
        for lab, (col, vals) in cols.items():
            ax[2].bar(labels, vals, bottom=bottom, color=col, label=lab); bottom += np.array(vals)
        ax[2].set_title(f"What each method outputs for UNSEEN species (threshold {FINAL_THRESHOLD})", fontsize=10)
        ax[2].set_ylabel("share of reads"); ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "results.png"), dpi=140)
    print(f"\nSaved tables, results.png and {MODEL_FILE} in '{args.out}'")

    # ---- step 8: real eDNA reads (optional)
    if args.reads:
        print("\nClassifying real eDNA reads...")
        classify_reads(args.reads, joblib.load(os.path.join(args.out, MODEL_FILE)), args.out)


if __name__ == "__main__":
    main()