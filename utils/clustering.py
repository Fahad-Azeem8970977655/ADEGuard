"""
ADE Clustering Module — ADEGuard
Modifier-aware & age-specific clustering using Sentence-BERT + HDBSCAN.
Falls back to TF-IDF + KMeans when heavy deps unavailable.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
#  Cluster Result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClusterResult:
    labels: np.ndarray
    embeddings_2d: np.ndarray
    cluster_names: Dict[int, str]
    n_clusters: int
    noise_ratio: float
    method: str


# ─────────────────────────────────────────────────────────────────────────────
#  Embedding Backends
# ─────────────────────────────────────────────────────────────────────────────

def _get_sbert_embeddings(texts: List[str]) -> Optional[np.ndarray]:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")   # lightweight SBERT
        emb = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return emb
    except Exception as e:
        print(f"⚠️  SBERT unavailable: {e}")
        return None


def _get_tfidf_embeddings(texts: List[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    vec = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
    X = vec.fit_transform(texts).toarray()
    if X.shape[1] > 50:
        svd = TruncatedSVD(n_components=min(50, X.shape[0]-1))
        X = svd.fit_transform(X)
    return X.astype(np.float32)


def get_embeddings(texts: List[str]) -> Tuple[np.ndarray, str]:
    emb = _get_sbert_embeddings(texts)
    if emb is not None:
        return emb, "sentence-bert"
    return _get_tfidf_embeddings(texts), "tfidf-svd"


# ─────────────────────────────────────────────────────────────────────────────
#  Dimensionality Reduction
# ─────────────────────────────────────────────────────────────────────────────

def reduce_to_2d(embeddings: np.ndarray) -> np.ndarray:
    n = embeddings.shape[0]
    if n < 4:
        # Too few points: just use first 2 dims or PCA
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        return pca.fit_transform(embeddings)
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, n-1))
        return reducer.fit_transform(embeddings)
    except Exception:
        pass
    from sklearn.manifold import TSNE
    perp = min(30, max(5, n // 3))
    return TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(embeddings)


# ─────────────────────────────────────────────────────────────────────────────
#  Clustering Backends
# ─────────────────────────────────────────────────────────────────────────────

def _hdbscan_cluster(embeddings: np.ndarray, min_cluster_size: int) -> np.ndarray:
    import hdbscan
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    return clusterer.fit_predict(embeddings)


def _kmeans_cluster(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return km.fit_predict(embeddings)


# ─────────────────────────────────────────────────────────────────────────────
#  Name Clusters from Top Terms
# ─────────────────────────────────────────────────────────────────────────────

def _name_clusters(texts: List[str], labels: np.ndarray) -> Dict[int, str]:
    from sklearn.feature_extraction.text import CountVectorizer
    names: Dict[int, str] = {-1: "🔘 Noise / Unclustered"}
    unique = [l for l in np.unique(labels) if l != -1]
    for cid in unique:
        cluster_texts = [t for t, l in zip(texts, labels) if l == cid]
        if not cluster_texts:
            names[cid] = f"Cluster {cid}"
            continue
        try:
            vec = CountVectorizer(max_features=5, ngram_range=(1, 2), stop_words="english")
            X = vec.fit_transform(cluster_texts)
            terms = vec.get_feature_names_out()
            scores = X.sum(axis=0).A1
            top_terms = [terms[i] for i in scores.argsort()[::-1][:3]]
            names[cid] = " | ".join(top_terms)
        except Exception:
            names[cid] = f"Cluster {cid}"
    return names


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def cluster_ades(
    texts: List[str],
    age_groups: Optional[List[str]] = None,
    modifiers: Optional[List[str]] = None,
    method: str = "auto",
    n_clusters: int = 6,
    filter_age_group: Optional[str] = None,
    filter_modifier: Optional[str] = None,
) -> Tuple[ClusterResult, pd.DataFrame]:
    """
    Main clustering function.

    Parameters
    ----------
    texts          : ADE text snippets to cluster
    age_groups     : parallel list of age group labels (used for filter / enrichment)
    modifiers      : parallel list of modifier labels (mild/moderate/severe/unspecified)
    method         : "hdbscan" | "kmeans" | "auto"
    n_clusters     : used when method == "kmeans"
    filter_age_group: if set, only cluster that age group
    filter_modifier : if set, only cluster that modifier
    """

    df = pd.DataFrame({
        "text": texts,
        "age_group": age_groups or ["Unknown"] * len(texts),
        "modifier": modifiers or ["unspecified"] * len(texts),
    })

    # Optional filtering
    mask = pd.Series([True] * len(df))
    if filter_age_group and filter_age_group != "All":
        mask &= df["age_group"] == filter_age_group
    if filter_modifier and filter_modifier != "All":
        mask &= df["modifier"] == filter_modifier

    df_sub = df[mask].copy()
    if len(df_sub) < 2:
        # Not enough data
        df_sub["cluster"] = 0
        df_sub["cluster_name"] = "All Samples"
        dummy = ClusterResult(
            labels=np.zeros(len(df_sub), dtype=int),
            embeddings_2d=np.zeros((len(df_sub), 2)),
            cluster_names={0: "All Samples"},
            n_clusters=1,
            noise_ratio=0.0,
            method="none"
        )
        return dummy, df_sub

    sub_texts = df_sub["text"].tolist()
    embeddings, emb_method = get_embeddings(sub_texts)
    embeddings_2d = reduce_to_2d(embeddings)

    # Cluster
    min_cs = max(2, len(sub_texts) // 10)
    if method == "auto":
        try:
            labels = _hdbscan_cluster(embeddings, min_cs)
            cluster_method = f"hdbscan+{emb_method}"
        except Exception:
            n_c = min(n_clusters, len(sub_texts) - 1)
            labels = _kmeans_cluster(embeddings, n_c)
            cluster_method = f"kmeans+{emb_method}"
    elif method == "hdbscan":
        try:
            labels = _hdbscan_cluster(embeddings, min_cs)
        except Exception:
            labels = _kmeans_cluster(embeddings, n_clusters)
        cluster_method = f"hdbscan+{emb_method}"
    else:
        n_c = min(n_clusters, len(sub_texts) - 1)
        labels = _kmeans_cluster(embeddings, n_c)
        cluster_method = f"kmeans+{emb_method}"

    cluster_names = _name_clusters(sub_texts, labels)
    n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
    noise_ratio = (labels == -1).sum() / len(labels) if len(labels) > 0 else 0.0

    df_sub = df_sub.copy()
    df_sub["cluster"] = labels
    df_sub["cluster_name"] = [cluster_names.get(l, f"Cluster {l}") for l in labels]
    df_sub["emb_x"] = embeddings_2d[:, 0]
    df_sub["emb_y"] = embeddings_2d[:, 1]

    result = ClusterResult(
        labels=labels,
        embeddings_2d=embeddings_2d,
        cluster_names=cluster_names,
        n_clusters=n_clusters_found,
        noise_ratio=noise_ratio,
        method=cluster_method
    )

    return result, df_sub


def build_cluster_dataframe(narratives_df: pd.DataFrame) -> Tuple[ClusterResult, pd.DataFrame]:
    """Convenience wrapper for full dataframe input."""
    texts      = narratives_df.get("primary_ade", narratives_df.get("text", pd.Series())).tolist()
    age_groups = narratives_df.get("age_group", pd.Series(["Unknown"] * len(texts))).tolist()
    modifiers  = narratives_df.get("modifier", pd.Series(["unspecified"] * len(texts))).tolist()
    return cluster_ades(texts, age_groups, modifiers)


if __name__ == "__main__":
    sample_texts = [
        "severe headache", "mild headache", "moderate headache",
        "anaphylaxis", "anaphylactic shock", "severe anaphylaxis",
        "injection site redness", "arm soreness", "mild arm pain",
        "fatigue", "severe fatigue", "mild tiredness",
        "chest pain", "myocarditis", "pericarditis",
        "fever", "high fever", "low-grade fever",
    ]
    result, df = cluster_ades(sample_texts, n_clusters=5)
    print(f"Method: {result.method}")
    print(f"Clusters: {result.n_clusters}  Noise: {result.noise_ratio:.1%}")
    print(df[["text", "cluster", "cluster_name"]].to_string())
