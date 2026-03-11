"""
Graph Similarity Computation for Shakespeare KGs

Computes pairwise distances between play knowledge graphs using:
  1. NetLSD  — spectral heat-kernel descriptor (primary metric)
  2. Weisfeiler-Lehman kernel via GraKeL (validation metric)
  3. Topology feature vectors (interpretable baseline)

All metrics produce a symmetric distance / similarity matrix that
downstream analysis.py consumes for clustering and UMAP.
"""

import json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from typing import Optional

from schemas import PLAYS, PlayInfo


# ── KG → NetworkX conversion ──────────────────────────────────────────────

def kg_to_networkx(kg_data: dict, directed: bool = False) -> nx.Graph:
    """
    Convert a KG JSON dict to a NetworkX graph.

    Nodes get 'label' (entity type) and 'name' attributes.
    Edges get 'label' (relation type) attribute.
    """
    G = nx.DiGraph() if directed else nx.Graph()

    id_to_name = {}
    for n in kg_data["nodes"]:
        nid = n["id"]
        G.add_node(nid, name=n["name"], label=n.get("label", "UNKNOWN"))
        id_to_name[nid] = n["name"]

    for r in kg_data["relations"]:
        src, tgt = r["source_id"], r["target_id"]
        if src in id_to_name and tgt in id_to_name:
            G.add_edge(src, tgt, label=r.get("label", "UNKNOWN"))

    return G


def load_all_kgs(output_dir: str = "output") -> dict[str, dict]:
    """
    Load all extracted KGs from output directory.

    Returns dict  play_key → raw KG dict.
    """
    kgs = {}
    for key in PLAYS:
        p = Path(output_dir) / f"{key}_kg.json"
        if p.exists():
            kgs[key] = json.loads(p.read_text(encoding="utf-8"))
    return kgs


# ── NetLSD Similarity ──────────────────────────────────────────────────────

def compute_netlsd_descriptors(
    kgs: dict[str, dict],
    n_timescales: int = 250,
) -> dict[str, np.ndarray]:
    """
    Compute NetLSD heat-kernel descriptors for each KG.

    Parameters
    ----------
    kgs : dict mapping play_key → KG dict
    n_timescales : int, length of descriptor vector (default 250)

    Returns
    -------
    dict mapping play_key → descriptor vector (np.ndarray of shape (n_timescales,))
    """
    import netlsd

    # netlsd expects a numpy array of timescale values
    timescales = np.linspace(0, 10, n_timescales)

    descriptors = {}
    for key, kg_data in kgs.items():
        G = kg_to_networkx(kg_data, directed=False)
        if len(G) < 2:
            print(f"  WARNING: {key} has < 2 nodes, skipping NetLSD")
            continue
        desc = netlsd.heat(G, timescales=timescales)
        descriptors[key] = desc
        print(f"  {key:20s}  {len(G):>4} nodes → descriptor[{len(desc)}]")

    return descriptors


def netlsd_distance_matrix(
    descriptors: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, list[str]]:
    """
    Compute pairwise L2 distances between NetLSD descriptors.

    Returns
    -------
    (distance_df, play_keys)  where distance_df is a symmetric DataFrame
    """
    import netlsd

    keys = sorted(descriptors.keys())
    n = len(keys)
    D = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            d = netlsd.compare(descriptors[keys[i]], descriptors[keys[j]])
            D[i, j] = d
            D[j, i] = d

    df = pd.DataFrame(D, index=keys, columns=keys)
    return df, keys


# ── Weisfeiler-Lehman Kernel (pure-Python implementation) ──────────────────

def _wl_hash_graph(G: nx.Graph, n_iter: int = 5) -> dict[str, int]:
    """
    Weisfeiler-Lehman label histogram for one graph.

    At each iteration, each node's label becomes a hash of its
    current label concatenated with its sorted neighbour labels.
    Returns the cumulative histogram of labels across all iterations.
    """
    from collections import Counter

    labels = {n: G.nodes[n].get("label", "UNKNOWN") for n in G.nodes()}
    histogram: dict[str, int] = Counter(labels.values())

    for _ in range(n_iter):
        new_labels = {}
        for node in G.nodes():
            neighbour_labels = sorted(labels[nb] for nb in G.neighbors(node))
            new_labels[node] = labels[node] + "|" + ",".join(neighbour_labels)
        labels = new_labels
        histogram.update(Counter(labels.values()))

    return dict(histogram)


def compute_wl_kernel(
    kgs: dict[str, dict],
    n_iter: int = 5,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute Weisfeiler-Lehman kernel matrix (pure Python, no GraKeL).

    Each graph is converted to a WL label histogram, and the kernel
    value is the dot product of normalised histograms.

    Returns
    -------
    (K, play_keys)  where K is (n, n) kernel matrix (similarity)
    """
    keys = sorted(kgs.keys())
    histograms = []

    for key in keys:
        G = kg_to_networkx(kgs[key], directed=False)
        h = _wl_hash_graph(G, n_iter)
        histograms.append(h)
        print(f"  {key:20s}  {len(G):>4} nodes → {len(h)} unique WL labels")

    # Build vocabulary
    all_labels = set()
    for h in histograms:
        all_labels.update(h.keys())
    vocab = sorted(all_labels)
    label_idx = {l: i for i, l in enumerate(vocab)}

    # Vectorise
    vectors = np.zeros((len(keys), len(vocab)))
    for i, h in enumerate(histograms):
        for label, count in h.items():
            vectors[i, label_idx[label]] = count

    # Normalise
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors_norm = vectors / norms

    # Kernel = dot product of normalised vectors
    K = vectors_norm @ vectors_norm.T

    return K, keys


def wl_distance_matrix(K: np.ndarray, keys: list[str]) -> pd.DataFrame:
    """Convert WL kernel (similarity) to distance: d = sqrt(K_ii + K_jj - 2*K_ij)."""
    n = K.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d2 = K[i, i] + K[j, j] - 2 * K[i, j]
            D[i, j] = D[j, i] = np.sqrt(max(d2, 0))
    return pd.DataFrame(D, index=keys, columns=keys)


# ── Topology Feature Vectors ──────────────────────────────────────────────

def compute_topology_features(kgs: dict[str, dict]) -> pd.DataFrame:
    """
    Compute interpretable topology features per play.

    Features:
        node_count, edge_count, density, avg_degree,
        avg_clustering, num_components,
        entity_type_entropy, relation_type_entropy,
        plus per-entity-type fractions and per-relation-type fractions.
    """
    from collections import Counter
    import math

    rows = []
    for key in sorted(kgs.keys()):
        kg = kgs[key]
        G = kg_to_networkx(kg, directed=False)
        meta = kg.get("metadata", {})

        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        density = nx.density(G)
        degrees = [d for _, d in G.degree()]
        avg_deg = np.mean(degrees) if degrees else 0

        # Clustering on undirected
        avg_clust = nx.average_clustering(G) if n_nodes > 2 else 0
        n_comp = nx.number_connected_components(G)

        # Entity type distribution
        et_dist = meta.get("entity_type_distribution", {})
        et_total = sum(et_dist.values()) or 1
        et_entropy = -sum(
            (c / et_total) * math.log2(c / et_total)
            for c in et_dist.values() if c > 0
        )

        # Relation type distribution
        rt_dist = meta.get("relation_type_distribution", {})
        rt_total = sum(rt_dist.values()) or 1
        rt_entropy = -sum(
            (c / rt_total) * math.log2(c / rt_total)
            for c in rt_dist.values() if c > 0
        )

        row = {
            "play_key": key,
            "genre": PLAYS[key].genre,
            "node_count": n_nodes,
            "edge_count": n_edges,
            "density": round(density, 4),
            "avg_degree": round(avg_deg, 2),
            "avg_clustering": round(avg_clust, 4),
            "num_components": n_comp,
            "entity_type_entropy": round(et_entropy, 3),
            "relation_type_entropy": round(rt_entropy, 3),
        }

        # Per-entity-type fractions
        for etype in ["CHARACTER", "FACTION", "LOCATION", "EVENT",
                       "OBJECT", "CONCEPT", "TITLE", "SUPERNATURAL"]:
            row[f"frac_{etype.lower()}"] = round(
                et_dist.get(etype, 0) / et_total, 4
            )

        # Per-relation-type fractions
        for rtype in ["LOVES", "HATES", "BETRAYS", "KILLS", "MURDERS",
                       "DECEIVES", "RULES", "SERVES", "OPPOSES",
                       "ALLIES_WITH", "CONSPIRES_AGAINST", "DISGUISES_AS",
                       "MANIPULATES", "FEARS", "FORGIVES", "CAUSES",
                       "PROPHESIES", "TRANSFORMS_INTO", "MOURNS",
                       "WOUNDS", "USURPS", "PURSUES"]:
            row[f"rel_{rtype.lower()}"] = round(
                rt_dist.get(rtype, 0) / rt_total, 4
            )

        rows.append(row)

    return pd.DataFrame(rows).set_index("play_key")


# ── Convenience ────────────────────────────────────────────────────────────

def save_distance_matrix(df: pd.DataFrame, path: str):
    """Save distance matrix as CSV."""
    df.to_csv(path)
    print(f"Saved distance matrix → {path}")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute Shakespeare KG similarity")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--metric", choices=["netlsd", "wl", "topology", "all"],
                        default="all")
    args = parser.parse_args()

    out = Path(args.output_dir)
    kgs = load_all_kgs(str(out))
    print(f"Loaded {len(kgs)} KGs")

    if args.metric in ("netlsd", "all"):
        print("\n── NetLSD Descriptors ──")
        descs = compute_netlsd_descriptors(kgs)
        D_netlsd, keys = netlsd_distance_matrix(descs)
        save_distance_matrix(D_netlsd, str(out / "netlsd_distance.csv"))

    if args.metric in ("wl", "all"):
        print("\n── Weisfeiler-Lehman Kernel ──")
        K, keys = compute_wl_kernel(kgs)
        D_wl = wl_distance_matrix(K, keys)
        save_distance_matrix(D_wl, str(out / "wl_distance.csv"))

    if args.metric in ("topology", "all"):
        print("\n── Topology Features ──")
        topo = compute_topology_features(kgs)
        topo.to_csv(str(out / "topology_features.csv"))
        print(f"Saved topology features → {out / 'topology_features.csv'}")
        print(topo.to_string())
