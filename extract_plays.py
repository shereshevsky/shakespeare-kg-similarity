"""
Shakespeare KG Extraction Pipeline

Extracts typed knowledge graphs from Shakespeare plays using GPT-4o
with a unified schema (same entity/relation types for all plays).

Usage:
    # Extract all plays (requires data/*.txt from download_plays.py)
    python extract_plays.py

    # Extract a single play
    python extract_plays.py --play hamlet

    # Dry-run (estimate cost only)
    python extract_plays.py --dry-run

    # Limit text for cheap testing
    python extract_plays.py --play hamlet --max-chars 5000
"""

import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# ── LlamaIndex imports ─────────────────────────────────────────────────────
from llama_index.core import Document, Settings
from llama_index.core.indices.property_graph import PropertyGraphIndex
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.graph_stores.types import EntityNode, Relation
from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# ── Pydantic 2.12+ compatibility patch ───────────────────────────────────
# LlamaIndex's get_entity_class / get_relation_class pass a plain list of
# strings to pydantic.create_model() as a field type.  Pydantic 2.12+
# rejects lists as types and requires a Literal.
#
# The fix: convert  list[str] → Literal["A", "B", …]  before calling
# create_model, while preserving the original function's full signature
# (including the critical `name=(str, ...)` field on Entity and the
# descriptive Field() annotations that guide the LLM).
#
# IMPORTANT: schema_llm.py imports the functions with
#     from .utils import get_entity_class, get_relation_class
# so we must patch BOTH the utils module AND the schema_llm module.
try:
    from typing import Literal as _Literal, Optional as _Optional, Any as _Any, Dict as _Dict, List as _List
    from llama_index.core.bridge.pydantic import create_model as _create_model, Field as _Field
    import llama_index.core.indices.property_graph.transformations.utils as _kg_utils
    import llama_index.core.indices.property_graph.transformations.schema_llm as _schema_llm

    def _patched_get_entity_class(possible_entities, entity_props, strict):
        # Convert list → Literal for Pydantic 2.12+
        raw_entities = possible_entities
        if isinstance(possible_entities, list):
            possible_entities = _Literal[tuple(possible_entities)]

        if not entity_props:
            return _create_model(
                "Entity",
                type=(
                    possible_entities if strict else str,
                    _Field(
                        ...,
                        description=(
                            "Entity in a knowledge graph. Only extract entities "
                            "with types that are listed as valid: "
                            + str(raw_entities)
                        ),
                    ),
                ),
                name=(str, ...),
            )
        else:
            return _create_model(
                "Entity",
                type=(
                    possible_entities if strict else str,
                    _Field(
                        ...,
                        description=(
                            "Entity in a knowledge graph. Only extract entities "
                            "with types that are listed as valid: "
                            + str(raw_entities)
                        ),
                    ),
                ),
                name=(str, ...),
                properties=(
                    _Optional[_Dict[str, _Any]],
                    _Field(
                        None,
                        description=(
                            "Properties of the entity. Only extract the following "
                            "valid properties: " + "\n".join(entity_props)
                        ),
                    ),
                ),
            )

    def _patched_get_relation_class(possible_relations, relation_props, strict):
        # Convert list → Literal for Pydantic 2.12+
        raw_relations = possible_relations
        if isinstance(possible_relations, list):
            possible_relations = _Literal[tuple(possible_relations)]

        if not relation_props:
            return _create_model(
                "Relation",
                type=(
                    possible_relations if strict else str,
                    _Field(
                        ...,
                        description=(
                            "Relation in a knowledge graph. Only extract relations "
                            "with types that are listed as valid: "
                            + str(raw_relations)
                        ),
                    ),
                ),
            )
        else:
            return _create_model(
                "Relation",
                type=(
                    possible_relations if strict else str,
                    _Field(
                        ...,
                        description=(
                            "Relation in a knowledge graph. Only extract relations "
                            "with types that are listed as valid: "
                            + str(raw_relations)
                        ),
                    ),
                ),
                properties=(
                    _Optional[_Dict[str, _Any]],
                    _Field(
                        None,
                        description=(
                            "Properties of the relation. Only extract the following "
                            "valid properties: " + "\n".join(relation_props)
                        ),
                    ),
                ),
            )

    # Patch both modules
    _kg_utils.get_entity_class = _patched_get_entity_class
    _kg_utils.get_relation_class = _patched_get_relation_class
    _schema_llm.get_entity_class = _patched_get_entity_class
    _schema_llm.get_relation_class = _patched_get_relation_class

    print("[patch] Applied Pydantic 2.12+ compatibility patch for LlamaIndex")
except Exception as _patch_err:
    print(f"[patch] Warning: Could not apply Pydantic patch: {_patch_err}")
# ── End patch ─────────────────────────────────────────────────────────────

from schemas import (
    PLAYS,
    VALIDATION_SCHEMA,
    get_entity_types,
    get_relation_types,
)


# ── Configuration ──────────────────────────────────────────────────────────

@dataclass
class ExtractionConfig:
    llm_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.0
    chunk_size: int = 1200
    chunk_overlap: int = 200
    max_triplets_per_chunk: int = 20
    num_workers: int = 1        # Must be 1 to avoid httpcore.PoolTimeout


@dataclass
class ExtractionResult:
    play_key: str
    play_title: str
    genre: str
    nodes: list
    relations: list
    metadata: dict = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def relation_count(self) -> int:
        return len(self.relations)

    def entity_type_distribution(self) -> dict:
        dist = {}
        for n in self.nodes:
            label = n.get("label", "UNKNOWN") if isinstance(n, dict) else getattr(n, "label", "UNKNOWN")
            dist[label] = dist.get(label, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))

    def relation_type_distribution(self) -> dict:
        dist = {}
        for r in self.relations:
            label = r.get("label", "UNKNOWN") if isinstance(r, dict) else getattr(r, "label", "UNKNOWN")
            dist[label] = dist.get(label, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))


# ── Core Extractor ─────────────────────────────────────────────────────────

class ShakespeareKGExtractor:
    """Extract typed KGs from Shakespeare plays using GPT-4o."""

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()
        self._setup_llm()

    def _setup_llm(self):
        """Create a fresh LLM client. Call before each play to reset connection pool."""
        Settings.llm = OpenAI(
            model=self.config.llm_model,
            temperature=self.config.temperature,
            timeout=120.0,
            max_retries=3,
            reuse_client=True,  # Keep client alive; num_workers=1 prevents pool exhaustion
        )
        Settings.embed_model = OpenAIEmbedding(model=self.config.embedding_model)
        Settings.chunk_size = self.config.chunk_size
        Settings.chunk_overlap = self.config.chunk_overlap

    def extract(self, text: str, play_key: str,
                max_chars: int = None) -> ExtractionResult:
        """Extract KG from play text."""
        play_info = PLAYS[play_key]

        if max_chars:
            text = text[:max_chars]

        print(f"\n{'='*60}")
        print(f"Extracting: {play_info.title} [{play_info.genre}]")
        print(f"Text: {len(text):,} chars / ~{len(text.split()):,} words")
        print(f"{'='*60}")

        # Schema-guided extractor
        kg_extractor = SchemaLLMPathExtractor(
            llm=Settings.llm,
            possible_entities=get_entity_types(),
            possible_relations=get_relation_types(),
            kg_validation_schema=VALIDATION_SCHEMA,
            strict=True,
            num_workers=self.config.num_workers,
            max_triplets_per_chunk=self.config.max_triplets_per_chunk,
        )

        document = Document(
            text=text,
            metadata={
                "title": play_info.title,
                "author": "William Shakespeare",
                "genre": play_info.genre,
                "play_key": play_key,
            },
        )

        memory_store = SimplePropertyGraphStore()

        t0 = time.time()
        index = PropertyGraphIndex.from_documents(
            documents=[document],
            kg_extractors=[kg_extractor],
            property_graph_store=memory_store,
            show_progress=True,
        )
        elapsed = time.time() - t0

        # Collect nodes and relations
        all_nodes = list(memory_store.graph.nodes.values())
        nodes = [n for n in all_nodes if isinstance(n, EntityNode)]
        entity_ids = {n.id for n in nodes}

        all_rels = list(memory_store.graph.relations.values())
        relations = [r for r in all_rels
                     if r.source_id in entity_ids and r.target_id in entity_ids]

        print(f"\n  Entities:  {len(nodes)}")
        print(f"  Relations: {len(relations)}")
        print(f"  Time:      {elapsed:.1f}s")

        return ExtractionResult(
            play_key=play_key,
            play_title=play_info.title,
            genre=play_info.genre,
            nodes=nodes,
            relations=relations,
            metadata={
                "extracted_at": datetime.now().isoformat(),
                "text_length": len(text),
                "word_count": len(text.split()),
                "extraction_time_s": round(elapsed, 1),
                "llm_model": self.config.llm_model,
                "chunk_size": self.config.chunk_size,
            },
        )


# ── Serialization ──────────────────────────────────────────────────────────

def _ser_node(n) -> dict:
    if isinstance(n, dict):
        return n
    return {"id": n.id, "name": n.name, "label": n.label,
            "properties": n.properties}


def _ser_rel(r) -> dict:
    if isinstance(r, dict):
        return r
    return {"source_id": r.source_id, "target_id": r.target_id,
            "label": r.label, "properties": r.properties}


def save_kg(result: ExtractionResult, path: str):
    """Save extraction result as JSON."""
    data = {
        "metadata": {
            "play_key": result.play_key,
            "play_title": result.play_title,
            "genre": result.genre,
            "node_count": result.node_count,
            "relation_count": result.relation_count,
            "entity_type_distribution": result.entity_type_distribution(),
            "relation_type_distribution": result.relation_type_distribution(),
            **result.metadata,
        },
        "nodes": [_ser_node(n) for n in result.nodes],
        "relations": [_ser_rel(r) for r in result.relations],
    }
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved → {path}")


def load_kg(path: str) -> dict:
    """Load KG JSON and return raw dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ── Cost Estimation ────────────────────────────────────────────────────────

def estimate_cost(data_dir: str = "data") -> dict:
    """Estimate GPT-4o API cost for extraction."""
    total_chars = 0
    plays_found = []

    for key in PLAYS:
        p = Path(data_dir) / f"{key}.txt"
        if p.exists():
            chars = p.stat().st_size
            total_chars += chars
            plays_found.append((key, chars))

    # Rough token estimate: 1 token ≈ 4 chars for English
    total_tokens = total_chars / 4
    # Output is ~30% of input for extraction
    output_tokens = total_tokens * 0.3

    input_cost = (total_tokens / 1000) * 0.005
    output_cost = (output_tokens / 1000) * 0.015
    total_cost = input_cost + output_cost

    return {
        "plays_found": len(plays_found),
        "total_chars": total_chars,
        "est_input_tokens": int(total_tokens),
        "est_output_tokens": int(output_tokens),
        "est_cost_usd": round(total_cost, 2),
        "per_play": [
            {"key": k, "chars": c, "est_tokens": c // 4}
            for k, c in plays_found
        ],
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract Shakespeare KGs")
    parser.add_argument("--play", help="Extract single play (key from schemas.py)")
    parser.add_argument("--data-dir", default="data", help="Directory with .txt files")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--max-chars", type=int, help="Limit text length (testing)")
    parser.add_argument("--dry-run", action="store_true", help="Estimate cost only")
    parser.add_argument("--resume", action="store_true",
                        help="Skip plays that already have output JSON files")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        est = estimate_cost(args.data_dir)
        print(f"\nCost Estimate ({est['plays_found']} plays found):")
        print(f"  Input tokens:  ~{est['est_input_tokens']:,}")
        print(f"  Output tokens: ~{est['est_output_tokens']:,}")
        print(f"  Estimated cost: ${est['est_cost_usd']:.2f}")
        print(f"\nPer play:")
        for p in est["per_play"]:
            print(f"  {p['key']:20s}  {p['est_tokens']:>8,} tokens")
        return

    extractor = ShakespeareKGExtractor()
    keys = [args.play] if args.play else list(PLAYS.keys())
    extraction_log = []

    for i, key in enumerate(keys):
        txt_path = Path(args.data_dir) / f"{key}.txt"
        if not txt_path.exists():
            print(f"\nSkipping {key}: {txt_path} not found")
            continue

        out_path = out_dir / f"{key}_kg.json"

        # --resume: skip plays that already have output files
        if args.resume and out_path.exists():
            existing = load_kg(str(out_path))
            meta = existing.get("metadata", {})
            extraction_log.append({
                "play_key": key,
                "genre": meta.get("genre", "?"),
                "nodes": meta.get("node_count", 0),
                "relations": meta.get("relation_count", 0),
                "time_s": meta.get("extraction_time_s", 0),
                "text_chars": meta.get("text_length", 0),
            })
            print(f"\n[resume] {key}: already extracted ({meta.get('node_count', '?')} nodes), skipping")
            continue

        # Reset LLM client before each play to get a fresh connection pool
        if i > 0:
            print(f"\n  Resetting connection pool...")
            import gc
            gc.collect()
            time.sleep(5)  # Let connections close
            extractor._setup_llm()

        text = txt_path.read_text(encoding="utf-8")
        result = extractor.extract(text, key, max_chars=args.max_chars)

        save_kg(result, str(out_path))

        extraction_log.append({
            "play_key": key,
            "genre": result.genre,
            "nodes": result.node_count,
            "relations": result.relation_count,
            "time_s": result.metadata.get("extraction_time_s"),
            "text_chars": result.metadata.get("text_length"),
        })

    # Save extraction log
    log_path = out_dir / "extraction_log.json"
    log_path.write_text(json.dumps(extraction_log, indent=2), encoding="utf-8")
    print(f"\nExtraction log → {log_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"EXTRACTION SUMMARY — {len(extraction_log)} plays")
    print(f"{'='*60}")
    total_n, total_r = 0, 0
    for entry in extraction_log:
        n, r = entry["nodes"], entry["relations"]
        total_n += n
        total_r += r
        print(f"  {entry['play_key']:20s} [{entry['genre']:8s}]  "
              f"{n:>4} nodes  {r:>4} rels  {entry['time_s']:>5.1f}s")
    print(f"  {'TOTAL':20s} {'':10s}  {total_n:>4} nodes  {total_r:>4} rels")


if __name__ == "__main__":
    main()
