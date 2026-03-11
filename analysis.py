"""
Clustering, Embedding & Genre-Signature Analysis

Takes distance matrices from similarity.py and produces:
  - Hierarchical clustering (dendrogram data)
  - Silhouette scores per play
  - UMAP 2-D embedding
  - Genre signature profiles (avg relation / entity distributions)
  - Permutation test for genre separability
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from typing import Optional

from schemas import PLAYS, GENRE_ORDER


# ── Hierarchical Clustering ───────────────────────────────────────────────

def hierarchical_clustering(
    distance_df: pd.DataFrame,
    method: str = "ward",
) -> "scipy.cluster.hierarchy.linkage":
    """
    Run agglomerative clustering on a distance matrix.

    Returns the linkage matrix (Z) from scipy.
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    D = distance_df.values
    np.fill_diagonal(D, 0)  # enforce zero diagonal
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=method)
    return Z


# ── Silhouette Analysis ───────────────────────────────────────────────────

def silhouette_scores(
    distance_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-play silhouette scores using genre as ground-truth labels.

    Returns DataFrame with columns: play_key, genre, silhouette.
    """
    from sklearn.metrics import silhouette_samples

    keys = list(distance_df.index)
    labels = [PLAYS[k].genre for k in keys]

    # Encode labels as integers
    genre_set = sorted(set(labels))
    label_map = {g: i for i, g in enumerate(genre_set)}
    y = np.array([label_map[l] for l in labels])

    scores = silhouette_samples(distance_df.values, y, metric="precomputed")

    return pd.DataFrame({
        "play_key": keys,
        "genre": labels,
        "silhouette": np.round(scores, 4),
    })


def overall_silhouette(distance_df: pd.DataFrame) -> float:
    """Return the mean silhouette score across all plays."""
    from sklearn.metrics import silhouette_score

    keys = list(distance_df.index)
    labels = [PLAYS[k].genre for k in keys]
    genre_set = sorted(set(labels))
    label_map = {g: i for i, g in enumerate(genre_set)}
    y = np.array([label_map[l] for l in labels])

    return float(silhouette_score(distance_df.values, y, metric="precomputed"))


# ── UMAP Embedding ─────────────────────────────────────────────────────────

def umap_embedding(
    distance_df: pd.DataFrame,
    n_neighbors: int = 5,
    min_dist: float = 0.3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Project distance matrix to 2-D via UMAP.

    Returns DataFrame with columns: play_key, genre, x, y.
    """
    import umap

    keys = list(distance_df.index)
    genres = [PLAYS[k].genre for k in keys]

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, len(keys) - 1),
        min_dist=min_dist,
        metric="precomputed",
        random_state=random_state,
    )
    coords = reducer.fit_transform(distance_df.values)

    return pd.DataFrame({
        "play_key": keys,
        "genre": genres,
        "x": coords[:, 0],
        "y": coords[:, 1],
    })


# ── Genre Signature Profiles ──────────────────────────────────────────────

def genre_signatures(
    topology_df: pd.DataFrame,
) -> dict[str, dict]:
    """
    Aggregate topology features per genre.

    Returns dict mapping genre → {feature_name: mean_value}.
    """
    sigs = {}
    for genre in GENRE_ORDER:
        sub = topology_df[topology_df["genre"] == genre]
        if sub.empty:
            continue
        # Select numeric columns only
        num = sub.select_dtypes(include=[np.number])
        sigs[genre] = num.mean().round(4).to_dict()
    return sigs


def relation_profiles(
    topology_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract per-genre average relation-type fractions.

    Returns DataFrame with genres as rows and relation types as columns.
    """
    rel_cols = [c for c in topology_df.columns if c.startswith("rel_")]
    rows = []
    for genre in GENRE_ORDER:
        sub = topology_df[topology_df["genre"] == genre]
        if sub.empty:
            continue
        means = sub[rel_cols].mean()
        means.name = genre
        rows.append(means)
    return pd.DataFrame(rows)


def entity_profiles(
    topology_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract per-genre average entity-type fractions.
    """
    et_cols = [c for c in topology_df.columns if c.startswith("frac_")]
    rows = []
    for genre in GENRE_ORDER:
        sub = topology_df[topology_df["genre"] == genre]
        if sub.empty:
            continue
        means = sub[et_cols].mean()
        means.name = genre
        rows.append(means)
    return pd.DataFrame(rows)


# ── Permutation Test ──────────────────────────────────────────────────────

def permutation_test(
    distance_df: pd.DataFrame,
    n_permutations: int = 5_000,
    random_state: int = 42,
) -> dict:
    """
    Test whether intra-genre distance is significantly smaller than
    inter-genre distance via permutation.

    Returns dict with observed_diff, p_value, n_permutations.
    """
    rng = np.random.RandomState(random_state)
    keys = list(distance_df.index)
    genres = np.array([PLAYS[k].genre for k in keys])
    D = distance_df.values
    n = len(keys)

    def mean_diff(labels):
        intra, inter = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if labels[i] == labels[j]:
                    intra.append(D[i, j])
                else:
                    inter.append(D[i, j])
        return np.mean(inter) - np.mean(intra)

    observed = mean_diff(genres)

    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(genres)
        if mean_diff(perm) >= observed:
            count += 1

    p_value = (count + 1) / (n_permutations + 1)

    return {
        "observed_diff": round(observed, 6),
        "p_value": round(p_value, 6),
        "n_permutations": n_permutations,
        "interpretation": (
            "Genre labels significantly predict KG distance (p < 0.05)"
            if p_value < 0.05 else
            "Genre labels do NOT significantly predict KG distance (p >= 0.05)"
        ),
    }


# ── Outlier Analysis ──────────────────────────────────────────────────────

def find_outliers(
    distance_df: pd.DataFrame,
    silhouette_df: pd.DataFrame,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Identify plays whose silhouette score is below threshold
    (i.e. they are closer to another genre's cluster than their own).
    """
    outliers = silhouette_df[silhouette_df["silhouette"] < threshold].copy()

    # For each outlier, find the nearest play from a different genre
    keys = list(distance_df.index)
    for idx in outliers.index:
        play = outliers.loc[idx, "play_key"]
        own_genre = outliers.loc[idx, "genre"]
        play_idx = keys.index(play)
        dists = distance_df.iloc[play_idx]

        nearest_other = None
        nearest_dist = float("inf")
        for k, d in dists.items():
            if k == play:
                continue
            if PLAYS[k].genre != own_genre and d < nearest_dist:
                nearest_dist = d
                nearest_other = k

        outliers.loc[idx, "nearest_other_genre_play"] = nearest_other
        outliers.loc[idx, "nearest_other_genre"] = PLAYS[nearest_other].genre if nearest_other else ""
        outliers.loc[idx, "distance_to_nearest"] = round(nearest_dist, 4)

    return outliers


# ── Full Analysis Pipeline ─────────────────────────────────────────────────

def run_full_analysis(
    distance_df: pd.DataFrame,
    topology_df: pd.DataFrame,
    output_dir: str = "output",
) -> dict:
    """
    Run the complete analysis pipeline and save results.

    Returns dict with all analysis results.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n── Hierarchical Clustering ──")
    Z = hierarchical_clustering(distance_df)

    print("── Silhouette Scores ──")
    sil_df = silhouette_scores(distance_df)
    sil_df.to_csv(str(out / "silhouette_scores.csv"), index=False)
    mean_sil = overall_silhouette(distance_df)
    print(f"  Mean silhouette: {mean_sil:.4f}")

    print("── UMAP Embedding ──")
    umap_df = umap_embedding(distance_df)
    umap_df.to_csv(str(out / "umap_coords.csv"), index=False)

    print("── Genre Signatures ──")
    sigs = genre_signatures(topology_df)
    rel_prof = relation_profiles(topology_df)
    ent_prof = entity_profiles(topology_df)
    rel_prof.to_csv(str(out / "relation_profiles.csv"))
    ent_prof.to_csv(str(out / "entity_profiles.csv"))

    print("── Permutation Test ──")
    perm = permutation_test(distance_df)
    print(f"  Observed diff: {perm['observed_diff']:.4f}")
    print(f"  p-value: {perm['p_value']:.4f}")
    print(f"  → {perm['interpretation']}")

    print("── Outlier Analysis ──")
    outliers = find_outliers(distance_df, sil_df)
    if not outliers.empty:
        outliers.to_csv(str(out / "outliers.csv"), index=False)
        for _, row in outliers.iterrows():
            print(f"  {row['play_key']} ({row['genre']}) → "
                  f"nearest {row['nearest_other_genre_play']} ({row['nearest_other_genre']})")
    else:
        print("  No outliers (all silhouettes > 0)")

    results = {
        "linkage": Z,
        "silhouette_df": sil_df,
        "mean_silhouette": mean_sil,
        "umap_df": umap_df,
        "genre_signatures": sigs,
        "relation_profiles": rel_prof,
        "entity_profiles": ent_prof,
        "permutation_test": perm,
        "outliers": outliers,
        "play_keys": list(distance_df.index),
    }

    # Save summary JSON
    summary = {
        "mean_silhouette": mean_sil,
        "permutation_test": perm,
        "genre_signatures": sigs,
        "n_outliers": len(outliers),
    }
    (out / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nSaved analysis summary → {out / 'analysis_summary.json'}")

    return results


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze Shakespeare KG similarity")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    out = Path(args.output_dir)

    # Load distance matrix
    dist_path = out / "netlsd_distance.csv"
    if not dist_path.exists():
        print(f"Distance matrix not found: {dist_path}")
        print("Run similarity.py first.")
        exit(1)

    distance_df = pd.read_csv(str(dist_path), index_col=0)

    # Load topology features
    topo_path = out / "topology_features.csv"
    if not topo_path.exists():
        print(f"Topology features not found: {topo_path}")
        print("Run similarity.py with --metric topology first.")
        exit(1)

    topology_df = pd.read_csv(str(topo_path), index_col=0)

    results = run_full_analysis(distance_df, topology_df, str(out))
