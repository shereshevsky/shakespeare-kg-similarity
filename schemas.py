"""
Unified Shakespeare Schema for Genre-Comparative Knowledge Graph Extraction

A single schema applied identically to all plays so that genre differences
emerge from content, not extraction bias.  Entity and relation types are
broad enough to cover comedies, tragedies, histories, and romances while
remaining specific enough to capture genre-discriminating signals
(e.g. DISGUISES_AS for comedies, KILLS for tragedies).
"""

from typing import Literal
from dataclasses import dataclass


# =============================================================================
# Entity Types
# =============================================================================

ShakespeareEntityType = Literal[
    "CHARACTER",       # Named persons (Hamlet, Prospero, Falstaff …)
    "FACTION",         # Families, armies, political groups (Montagues, Yorkists)
    "LOCATION",        # Places (Verona, Denmark, the Forest of Arden)
    "EVENT",           # Named or significant events (the battle, the wedding)
    "OBJECT",          # Props & artifacts (the crown, the letter, the poison)
    "CONCEPT",         # Abstract ideas (honour, jealousy, fate, mercy)
    "TITLE",           # Ranks & offices (King, Duke, General)
    "SUPERNATURAL",    # Ghosts, witches, fairies, magic, prophecies
]


# =============================================================================
# Relation Types
# =============================================================================

ShakespeareRelationType = Literal[
    # Emotional / Social
    "LOVES",
    "HATES",
    "FEARS",
    "FORGIVES",
    "PURSUES",
    "MOURNS",

    # Conflict / Violence
    "BETRAYS",
    "KILLS",
    "WOUNDS",
    "OPPOSES",
    "CONSPIRES_AGAINST",

    # Power / Hierarchy
    "RULES",
    "SERVES",
    "ALLIES_WITH",
    "USURPS",

    # Deception / Transformation
    "DECEIVES",
    "DISGUISES_AS",
    "MANIPULATES",

    # Causation / Narrative
    "CAUSES",
    "PROPHESIES",
    "TRANSFORMS_INTO",
]


# =============================================================================
# Validation Schema  (allowed subject → relation → object triples)
# =============================================================================

VALIDATION_SCHEMA = [
    # Character interactions
    ("CHARACTER", "LOVES", "CHARACTER"),
    ("CHARACTER", "HATES", "CHARACTER"),
    ("CHARACTER", "FEARS", "CHARACTER"),
    ("CHARACTER", "FEARS", "SUPERNATURAL"),
    ("CHARACTER", "FEARS", "CONCEPT"),
    ("CHARACTER", "FORGIVES", "CHARACTER"),
    ("CHARACTER", "PURSUES", "CHARACTER"),
    ("CHARACTER", "MOURNS", "CHARACTER"),

    # Conflict
    ("CHARACTER", "BETRAYS", "CHARACTER"),
    ("CHARACTER", "KILLS", "CHARACTER"),
    ("CHARACTER", "WOUNDS", "CHARACTER"),
    ("CHARACTER", "OPPOSES", "CHARACTER"),
    ("CHARACTER", "OPPOSES", "FACTION"),
    ("CHARACTER", "CONSPIRES_AGAINST", "CHARACTER"),
    ("FACTION", "OPPOSES", "FACTION"),

    # Power
    ("CHARACTER", "RULES", "LOCATION"),
    ("CHARACTER", "RULES", "FACTION"),
    ("CHARACTER", "SERVES", "CHARACTER"),
    ("CHARACTER", "ALLIES_WITH", "CHARACTER"),
    ("CHARACTER", "USURPS", "CHARACTER"),
    ("CHARACTER", "USURPS", "TITLE"),
    ("FACTION", "ALLIES_WITH", "FACTION"),

    # Deception
    ("CHARACTER", "DECEIVES", "CHARACTER"),
    ("CHARACTER", "DISGUISES_AS", "CHARACTER"),
    ("CHARACTER", "MANIPULATES", "CHARACTER"),

    # Supernatural / Causation
    ("SUPERNATURAL", "PROPHESIES", "EVENT"),
    ("SUPERNATURAL", "PROPHESIES", "CHARACTER"),
    ("SUPERNATURAL", "CAUSES", "EVENT"),
    ("CHARACTER", "CAUSES", "EVENT"),
    ("EVENT", "CAUSES", "EVENT"),
    ("CONCEPT", "CAUSES", "EVENT"),
    ("CHARACTER", "TRANSFORMS_INTO", "CHARACTER"),
    ("SUPERNATURAL", "TRANSFORMS_INTO", "CHARACTER"),
]


# =============================================================================
# Play Metadata
# =============================================================================

@dataclass
class PlayInfo:
    key: str            # filesystem-safe slug  e.g. "hamlet"
    title: str          # full title
    genre: str          # comedy | tragedy | history | romance
    year: int           # approximate composition year
    acts: int = 5       # number of acts (always 5 for Shakespeare)


PLAYS = {
    # ---------- Comedies ----------
    "midsummer": PlayInfo("midsummer", "A Midsummer Night's Dream", "comedy", 1596),
    "much_ado":  PlayInfo("much_ado", "Much Ado About Nothing", "comedy", 1599),
    "twelfth_night": PlayInfo("twelfth_night", "Twelfth Night", "comedy", 1602),
    "merchant":  PlayInfo("merchant", "The Merchant of Venice", "comedy", 1597),

    # ---------- Tragedies ----------
    "hamlet":    PlayInfo("hamlet", "Hamlet", "tragedy", 1601),
    "macbeth":   PlayInfo("macbeth", "Macbeth", "tragedy", 1606),
    "othello":   PlayInfo("othello", "Othello", "tragedy", 1604),
    "king_lear": PlayInfo("king_lear", "King Lear", "tragedy", 1606),

    # ---------- Histories ----------
    "richard_iii":  PlayInfo("richard_iii", "Richard III", "history", 1593),
    "henry_iv_1":   PlayInfo("henry_iv_1", "Henry IV, Part 1", "history", 1597),
    "henry_v":      PlayInfo("henry_v", "Henry V", "history", 1599),
    "julius_caesar": PlayInfo("julius_caesar", "Julius Caesar", "history", 1599),

    # ---------- Romances ----------
    "tempest":       PlayInfo("tempest", "The Tempest", "romance", 1611),
    "winters_tale":  PlayInfo("winters_tale", "The Winter's Tale", "romance", 1611),
    "cymbeline":     PlayInfo("cymbeline", "Cymbeline", "romance", 1611),
}


# Helper look-ups
GENRE_COLORS = {
    "comedy":  "#2A9D8F",   # teal
    "tragedy": "#E63946",   # crimson
    "history": "#4169E1",   # royal blue
    "romance": "#9B5DE5",   # purple
}

GENRE_ORDER = ["comedy", "tragedy", "history", "romance"]

ENTITY_TYPE_COLORS = {
    "CHARACTER":    "#DC143C",
    "FACTION":      "#228B22",
    "LOCATION":     "#4169E1",
    "EVENT":        "#FF8C00",
    "OBJECT":       "#808080",
    "CONCEPT":      "#FFD700",
    "TITLE":        "#8B4513",
    "SUPERNATURAL": "#9B59B6",
}


def get_entity_types() -> list[str]:
    """Return all entity types as a plain list of strings."""
    return [
        "CHARACTER", "FACTION", "LOCATION", "EVENT",
        "OBJECT", "CONCEPT", "TITLE", "SUPERNATURAL",
    ]


def get_relation_types() -> list[str]:
    """Return all relation types as a plain list of strings."""
    return [
        "LOVES", "HATES", "FEARS", "FORGIVES", "PURSUES", "MOURNS",
        "BETRAYS", "KILLS", "WOUNDS", "OPPOSES", "CONSPIRES_AGAINST",
        "RULES", "SERVES", "ALLIES_WITH", "USURPS",
        "DECEIVES", "DISGUISES_AS", "MANIPULATES",
        "CAUSES", "PROPHESIES", "TRANSFORMS_INTO",
    ]


def get_plays_by_genre(genre: str) -> list[PlayInfo]:
    """Return all plays belonging to *genre*."""
    return [p for p in PLAYS.values() if p.genre == genre]
