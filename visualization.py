"""
Publication-Quality Visualizations for Shakespeare KG Genre Similarity

Produces 7 figures consistent with the series' matplotlib style:
  1. Dendrogram — hierarchical clustering tree
  2. Distance Heatmap — pairwise KG distances
  3. UMAP Scatter — 2-D genre clusters
  4. Silhouette Bar — per-play silhouette scores
  5. Genre Radar — relation-type profiles per genre
  6. Extraction Overview — nodes + relations per play
  7. Pipeline Diagram — method flow chart
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
from typing import Optional

from schemas import PLAYS, GENRE_COLORS, GENRE_ORDER


# ── Style Defaults ─────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})

BACKGROUND = "#FAFAFA"


def _genre_color(key: str) -> str:
    return GENRE_COLORS.get(PLAYS[key].genre, "#888888")


def _short_title(key: str) -> str:
    """Short display name for a play."""
    titles = {
        "midsummer": "Midsummer",
        "much_ado": "Much Ado",
        "twelfth_night": "Twelfth Night",
        "merchant": "Merchant",
        "hamlet": "Hamlet",
        "macbeth": "Macbeth",
        "othello": "Othello",
        "king_lear": "King Lear",
        "richard_iii": "Richard III",
        "henry_iv_1": "Henry IV.1",
        "henry_v": "Henry V",
        "julius_caesar": "Julius Caesar",
        "tempest": "Tempest",
        "winters_tale": "Winter's Tale",
        "cymbeline": "Cymbeline",
    }
    return titles.get(key, key.replace("_", " ").title())


# ── 1. Dendrogram ─────────────────────────────────────────────────────────

def plot_dendrogram(
    linkage_Z,
    play_keys: list[str],
    output_path: str = None,
):
    """Hierarchical clustering dendrogram with genre-coloured leaves."""
    from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    labels = [_short_title(k) for k in play_keys]

    # Use genre colours for leaf labels
    set_link_color_palette(list(GENRE_COLORS.values()))

    dend = dendrogram(
        linkage_Z,
        labels=labels,
        ax=ax,
        leaf_rotation=35,
        leaf_font_size=10,
        above_threshold_color="#888888",
    )

    # Colour the x-tick labels by genre
    xlbls = ax.get_xticklabels()
    for lbl in xlbls:
        txt = lbl.get_text()
        for k, v in {_short_title(k): k for k in play_keys}.items():
            if k == txt:
                lbl.set_color(_genre_color(v))
                lbl.set_fontweight("bold")
                break

    ax.set_ylabel("Distance")
    ax.set_title("Hierarchical Clustering of Shakespeare KGs by Spectral Distance")

    # Legend
    patches = [mpatches.Patch(color=GENRE_COLORS[g], label=g.title())
               for g in GENRE_ORDER]
    ax.legend(handles=patches, loc="upper right", framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 2. Distance Heatmap ───────────────────────────────────────────────────

def plot_distance_heatmap(
    distance_df: pd.DataFrame,
    output_path: str = None,
):
    """Annotated heatmap of pairwise KG distances."""
    # Sort by genre then by key
    keys = sorted(distance_df.index,
                  key=lambda k: (GENRE_ORDER.index(PLAYS[k].genre), k))
    D = distance_df.loc[keys, keys].values
    labels = [_short_title(k) for k in keys]

    fig, ax = plt.subplots(figsize=(11, 10))
    fig.patch.set_facecolor(BACKGROUND)

    im = ax.imshow(D, cmap="YlOrRd", interpolation="nearest")
    plt.colorbar(im, ax=ax, shrink=0.8, label="NetLSD Distance")

    ax.set_xticks(range(len(keys)))
    ax.set_yticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    # Colour tick labels by genre
    for i, k in enumerate(keys):
        c = _genre_color(k)
        ax.get_xticklabels()[i].set_color(c)
        ax.get_yticklabels()[i].set_color(c)

    # Annotate cells
    for i in range(len(keys)):
        for j in range(len(keys)):
            val = D[i, j]
            color = "white" if val > D.max() * 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    # Draw genre-block borders
    boundaries = []
    prev_genre = PLAYS[keys[0]].genre
    for i, k in enumerate(keys):
        if PLAYS[k].genre != prev_genre:
            boundaries.append(i - 0.5)
            prev_genre = PLAYS[k].genre

    for b in boundaries:
        ax.axhline(b, color="black", linewidth=1.5)
        ax.axvline(b, color="black", linewidth=1.5)

    ax.set_title("Pairwise KG Distance (NetLSD)")
    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 3. UMAP Scatter ───────────────────────────────────────────────────────

def plot_umap_scatter(
    umap_df: pd.DataFrame,
    topology_df: pd.DataFrame = None,
    output_path: str = None,
):
    """2-D UMAP embedding coloured by genre, sized by graph size."""
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    for genre in GENRE_ORDER:
        sub = umap_df[umap_df["genre"] == genre]
        sizes = []
        for _, row in sub.iterrows():
            s = 150
            if topology_df is not None and row["play_key"] in topology_df.index:
                nc = topology_df.loc[row["play_key"], "node_count"]
                s = max(80, min(400, nc * 0.8))
            sizes.append(s)

        ax.scatter(
            sub["x"], sub["y"],
            s=sizes,
            c=GENRE_COLORS[genre],
            label=genre.title(),
            edgecolors="white",
            linewidths=1.2,
            alpha=0.85,
            zorder=3,
        )

        for _, row in sub.iterrows():
            ax.annotate(
                _short_title(row["play_key"]),
                (row["x"], row["y"]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8,
                fontweight="bold",
                color=GENRE_COLORS[genre],
            )

    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Shakespeare Plays in KG Similarity Space (UMAP)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 4. Silhouette Bar ─────────────────────────────────────────────────────

def plot_silhouette(
    silhouette_df: pd.DataFrame,
    mean_score: float,
    output_path: str = None,
):
    """Per-play silhouette scores grouped by genre."""
    # Sort by genre then by silhouette (descending)
    df = silhouette_df.copy()
    df["genre_order"] = df["genre"].map(
        {g: i for i, g in enumerate(GENRE_ORDER)}
    )
    df = df.sort_values(["genre_order", "silhouette"], ascending=[True, False])

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    colors = [GENRE_COLORS[g] for g in df["genre"]]
    bars = ax.barh(
        range(len(df)), df["silhouette"],
        color=colors, edgecolor="white", linewidth=0.5,
    )

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(
        [_short_title(k) for k in df["play_key"]],
        fontsize=9,
    )

    # Mean line
    ax.axvline(mean_score, color="#333333", linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_score:.3f}")

    # Zero line
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Silhouette Coefficient")
    ax.set_title("Genre Clustering Quality — Per-Play Silhouette Scores")
    ax.legend(loc="lower right", fontsize=9)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 5. Genre Radar ─────────────────────────────────────────────────────────

def plot_genre_radar(
    relation_profiles_df: pd.DataFrame,
    output_path: str = None,
):
    """Radar chart showing relation-type profiles per genre."""
    # Pick the most discriminating relation types (top 10 by variance)
    variances = relation_profiles_df.var()
    top_rels = variances.nlargest(10).index.tolist()

    data = relation_profiles_df[top_rels]
    categories = [c.replace("rel_", "").replace("_", " ").upper() for c in top_rels]

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(BACKGROUND)

    for genre in data.index:
        values = data.loc[genre].tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2,
                color=GENRE_COLORS.get(genre, "#888"),
                label=genre.title(), markersize=5)
        ax.fill(angles, values, alpha=0.1,
                color=GENRE_COLORS.get(genre, "#888"))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=8)
    ax.set_title("Genre Relation-Type Profiles", y=1.08, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 6. Extraction Overview ────────────────────────────────────────────────

def plot_extraction_overview(
    kgs: dict[str, dict],
    output_path: str = None,
):
    """Bar chart of nodes + relations per play, coloured by genre."""
    # Sort by genre then title
    keys = sorted(kgs.keys(),
                  key=lambda k: (GENRE_ORDER.index(PLAYS[k].genre), k))

    nodes_counts = []
    rels_counts = []
    for k in keys:
        meta = kgs[k].get("metadata", {})
        nodes_counts.append(meta.get("node_count", len(kgs[k].get("nodes", []))))
        rels_counts.append(meta.get("relation_count", len(kgs[k].get("relations", []))))

    x = np.arange(len(keys))
    w = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    colors = [_genre_color(k) for k in keys]

    bars1 = ax.bar(x - w/2, nodes_counts, w, color=colors,
                   edgecolor="white", linewidth=0.5, label="Entities")
    bars2 = ax.bar(x + w/2, rels_counts, w, color=colors,
                   edgecolor="white", linewidth=0.5, label="Relations",
                   alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [_short_title(k) for k in keys],
        rotation=35, ha="right", fontsize=9,
    )
    ax.set_ylabel("Count")
    ax.set_title("Extracted Knowledge Graph Size by Play")

    # Annotate totals
    for i, (n, r) in enumerate(zip(nodes_counts, rels_counts)):
        ax.text(i, max(n, r) + 5, f"{n+r}", ha="center", fontsize=7,
                fontweight="bold", color="#333")

    # Genre legend
    patches = [mpatches.Patch(color=GENRE_COLORS[g], label=g.title())
               for g in GENRE_ORDER]
    # Data legend
    patches.append(mpatches.Patch(facecolor="#888", alpha=1.0, label="Entities"))
    patches.append(mpatches.Patch(facecolor="#888", alpha=0.5, label="Relations"))
    ax.legend(handles=patches, loc="upper right", fontsize=8, ncol=2)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── 7. Pipeline Diagram ───────────────────────────────────────────────────

def plot_pipeline_diagram(output_path: str = None):
    """Horizontal flow chart of the experiment pipeline."""
    fig, ax = plt.subplots(figsize=(16, 4))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-1, 2)
    ax.axis("off")

    stages = [
        ("15 Play\nTexts", "#4169E1"),
        ("Sentence\nChunking", "#2A9D8F"),
        ("GPT-4o\nExtraction", "#E63946"),
        ("15 Typed\nKGs", "#9B5DE5"),
        ("NetLSD\nDescriptors", "#FF8C00"),
        ("Distance\nMatrix", "#228B22"),
        ("Clustering\n& UMAP", "#DC143C"),
    ]

    box_w, box_h = 1.2, 1.0
    gap = 0.35
    y_center = 0.5

    for i, (label, color) in enumerate(stages):
        x = i * (box_w + gap)
        box = FancyBboxPatch(
            (x, y_center - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="white",
            linewidth=2, alpha=0.9,
        )
        ax.add_patch(box)
        ax.text(x + box_w / 2, y_center, label,
                ha="center", va="center", fontsize=9,
                fontweight="bold", color="white")

        # Arrow to next
        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(x + box_w + gap * 0.15, y_center),
                xytext=(x + box_w + 0.02, y_center),
                arrowprops=dict(arrowstyle="->", color="#555", lw=2),
            )

    ax.set_title("Experiment Pipeline", fontsize=14, fontweight="bold", pad=20)

    if output_path:
        fig.savefig(output_path)
        print(f"  Saved → {output_path}")
    plt.close(fig)


# ── Generate All ───────────────────────────────────────────────────────────

def generate_all_figures(
    analysis_results: dict,
    distance_df: pd.DataFrame,
    topology_df: pd.DataFrame,
    kgs: dict[str, dict],
    output_dir: str = "output/visualizations",
):
    """Generate all 7 publication figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\nGenerating figures...")

    print("  [1/7] Dendrogram")
    plot_dendrogram(
        analysis_results["linkage"],
        analysis_results["play_keys"],
        str(out / "dendrogram.png"),
    )

    print("  [2/7] Distance Heatmap")
    plot_distance_heatmap(distance_df, str(out / "distance_heatmap.png"))

    print("  [3/7] UMAP Scatter")
    plot_umap_scatter(
        analysis_results["umap_df"],
        topology_df,
        str(out / "umap_scatter.png"),
    )

    print("  [4/7] Silhouette Bar")
    plot_silhouette(
        analysis_results["silhouette_df"],
        analysis_results["mean_silhouette"],
        str(out / "silhouette_bar.png"),
    )

    print("  [5/7] Genre Radar")
    plot_genre_radar(
        analysis_results["relation_profiles"],
        str(out / "genre_radar.png"),
    )

    print("  [6/7] Extraction Overview")
    plot_extraction_overview(kgs, str(out / "extraction_overview.png"))

    print("  [7/7] Pipeline Diagram")
    plot_pipeline_diagram(str(out / "pipeline_diagram.png"))

    print(f"\nAll 7 figures saved to {out}/")
