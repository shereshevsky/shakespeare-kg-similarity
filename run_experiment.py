"""
End-to-End Orchestrator for Shakespeare KG Similarity Experiment

Usage:
    # Full pipeline (requires data/*.txt and OPENAI_API_KEY)
    python run_experiment.py

    # Skip extraction (use pre-existing KGs)
    python run_experiment.py --skip-extraction

    # Analysis + visualization only
    python run_experiment.py --skip-extraction --skip-similarity

    # Dry-run (cost estimate)
    python run_experiment.py --dry-run
"""

import gc
import json
import sys
import time
from pathlib import Path

import pandas as pd


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Shakespeare KG Experiment")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--skip-similarity", action="store_true")
    parser.add_argument("--max-chars", type=int, help="Limit text (testing)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip plays that already have output KG files")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    viz_dir = out / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    # ── Step 0: Dry Run ────────────────────────────────────────────────
    if args.dry_run:
        from extract_plays import estimate_cost
        est = estimate_cost(args.data_dir)
        print(f"\n{'='*60}")
        print(f"DRY RUN — Cost Estimate ({est['plays_found']} plays)")
        print(f"{'='*60}")
        print(f"  Input tokens:  ~{est['est_input_tokens']:,}")
        print(f"  Output tokens: ~{est['est_output_tokens']:,}")
        print(f"  Estimated cost: ${est['est_cost_usd']:.2f}")
        return

    # ── Step 1: Extraction ─────────────────────────────────────────────
    if not args.skip_extraction:
        print(f"\n{'='*60}")
        print("STEP 1: KG Extraction")
        print(f"{'='*60}")

        from extract_plays import ShakespeareKGExtractor, save_kg, load_kg, ExtractionConfig
        from schemas import PLAYS

        extractor = ShakespeareKGExtractor()
        extraction_log = []

        for i, key in enumerate(PLAYS):
            txt_path = Path(args.data_dir) / f"{key}.txt"
            if not txt_path.exists():
                print(f"  SKIP {key}: {txt_path} not found")
                continue

            kg_path = out / f"{key}_kg.json"

            # --resume: skip plays that already have output files
            if args.resume and kg_path.exists():
                existing = load_kg(str(kg_path))
                meta = existing.get("metadata", {})
                extraction_log.append({
                    "play_key": key,
                    "genre": meta.get("genre", "?"),
                    "nodes": meta.get("node_count", 0),
                    "relations": meta.get("relation_count", 0),
                    "time_s": meta.get("extraction_time_s", 0),
                })
                print(f"  [resume] {key}: already extracted "
                      f"({meta.get('node_count', '?')} nodes), skipping")
                continue

            # Reset LLM client between plays to get fresh connection pool
            if i > 0:
                print(f"\n  Resetting connection pool...")
                gc.collect()
                time.sleep(5)
                extractor._setup_llm()

            text = txt_path.read_text(encoding="utf-8")
            result = extractor.extract(text, key, max_chars=args.max_chars)
            save_kg(result, str(kg_path))

            extraction_log.append({
                "play_key": key,
                "genre": result.genre,
                "nodes": result.node_count,
                "relations": result.relation_count,
                "time_s": result.metadata.get("extraction_time_s"),
            })

        (out / "extraction_log.json").write_text(
            json.dumps(extraction_log, indent=2), encoding="utf-8"
        )
        print(f"\nExtraction complete: {len(extraction_log)} plays")
    else:
        print("\n[Skipping extraction]")

    # ── Step 2: Similarity ─────────────────────────────────────────────
    if not args.skip_similarity:
        print(f"\n{'='*60}")
        print("STEP 2: Graph Similarity")
        print(f"{'='*60}")

        from similarity import (
            load_all_kgs,
            compute_netlsd_descriptors,
            netlsd_distance_matrix,
            compute_wl_kernel,
            wl_distance_matrix,
            compute_topology_features,
            save_distance_matrix,
        )

        kgs = load_all_kgs(str(out))
        print(f"  Loaded {len(kgs)} KGs")

        print("\n  NetLSD...")
        descs = compute_netlsd_descriptors(kgs)
        D_netlsd, keys = netlsd_distance_matrix(descs)
        save_distance_matrix(D_netlsd, str(out / "netlsd_distance.csv"))

        print("\n  Weisfeiler-Lehman...")
        try:
            K, keys = compute_wl_kernel(kgs)
            D_wl = wl_distance_matrix(K, keys)
            save_distance_matrix(D_wl, str(out / "wl_distance.csv"))
        except Exception as e:
            print(f"  WL kernel failed: {e}")

        print("\n  Topology features...")
        topo = compute_topology_features(kgs)
        topo.to_csv(str(out / "topology_features.csv"))
        print(f"  Saved topology features")
    else:
        print("\n[Skipping similarity]")

    # ── Step 3: Analysis ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("STEP 3: Analysis & Clustering")
    print(f"{'='*60}")

    from analysis import run_full_analysis

    distance_df = pd.read_csv(str(out / "netlsd_distance.csv"), index_col=0)
    topology_df = pd.read_csv(str(out / "topology_features.csv"), index_col=0)

    results = run_full_analysis(distance_df, topology_df, str(out))

    # ── Step 4: Visualization ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print("STEP 4: Visualization")
    print(f"{'='*60}")

    from similarity import load_all_kgs
    from visualization import generate_all_figures

    kgs = load_all_kgs(str(out))
    generate_all_figures(results, distance_df, topology_df, kgs, str(viz_dir))

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*60}")
    print(f"  KGs:           {len(kgs)}")
    print(f"  Mean silhouette: {results['mean_silhouette']:.4f}")
    perm = results["permutation_test"]
    print(f"  Permutation p:   {perm['p_value']:.4f} → {perm['interpretation']}")
    print(f"  Outliers:        {len(results['outliers'])}")
    print(f"  Figures:         {viz_dir}/")


if __name__ == "__main__":
    main()
