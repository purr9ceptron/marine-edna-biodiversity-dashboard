
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ASV_FILE = "ESI22.COI.FilteredMergedASVtable.csv"


def cluster_samples(asv_file=ASV_FILE, k=4):
    df = pd.read_csv(asv_file)
    sample_cols = [c for c in df.columns if c.startswith("Sample.")]
    counts = df.groupby("Species")[sample_cols].sum().T
    counts = counts[counts.sum(axis=1) > 0]
    X = counts.div(counts.sum(axis=1), axis=0)
    coords = PCA(n_components=2, random_state=0).fit_transform(X)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)

    out = pd.DataFrame({"Sample": X.index, "PC1": coords[:, 0], "PC2": coords[:, 1],
                        "Cluster": labels + 1})

    top = {c + 1: ", ".join(X[labels == c].mean().nlargest(3).index)
           for c in range(k)}
    return out, top, silhouette_score(X, labels)


if __name__ == "__main__":
    out, top, score = cluster_samples()
    print(round(score, 3)); print(out["Cluster"].value_counts().sort_index()); print(top)
