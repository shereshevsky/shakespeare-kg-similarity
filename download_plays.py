"""
Download and split Shakespeare plays from Project Gutenberg.

Run once to populate data/ with individual play text files.
Requires internet access.

Usage:
    python download_plays.py
    python download_plays.py --debug     # print diagnostics
"""

import os
import re
import sys
import urllib.request
from pathlib import Path

from schemas import PLAYS

# ── Gutenberg Complete Works URL ──────────────────────────────────────────
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"

# ── All known section titles in the Gutenberg Complete Works ──────────────
# The file lists plays in roughly alphabetical order, preceded by
# sonnets and poems.  Each section starts with an ALL-CAPS title
# on its own line, typically preceded by several blank lines.
#
# IMPORTANT: The file also has a TABLE OF CONTENTS near the top where
# every title appears once.  We must skip the TOC and only use the
# *second* (or later) occurrence of each title — the actual section header.
#
# We include apostrophe variants (straight ' and curly ') and
# hyphen variants (with/without) to handle encoding differences.

# Mapping from play_key → list of possible title strings
PLAY_MARKERS = {
    "midsummer":      ["A MIDSUMMER NIGHT'S DREAM",
                       "A MIDSUMMER-NIGHT'S DREAM",
                       "A MIDSUMMER NIGHT\u2019S DREAM",
                       "A MIDSUMMER-NIGHT\u2019S DREAM"],
    "much_ado":       ["MUCH ADO ABOUT NOTHING"],
    "twelfth_night":  ["TWELFTH NIGHT; OR, WHAT YOU WILL",
                       "TWELFTH NIGHT"],
    "merchant":       ["THE MERCHANT OF VENICE"],
    "hamlet":         ["THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"],
    "macbeth":        ["THE TRAGEDY OF MACBETH"],
    "othello":        ["THE TRAGEDY OF OTHELLO, THE MOOR OF VENICE"],
    "king_lear":      ["THE TRAGEDY OF KING LEAR"],
    "richard_iii":    ["THE TRAGEDY OF KING RICHARD THE THIRD",
                       "THE LIFE AND DEATH OF RICHARD THE THIRD",
                       "KING RICHARD THE THIRD",
                       "KING RICHARD III",
                       "RICHARD III"],
    "henry_iv_1":     ["THE FIRST PART OF KING HENRY THE FOURTH"],
    "henry_v":        ["THE LIFE OF KING HENRY THE FIFTH"],
    "julius_caesar":  ["THE TRAGEDY OF JULIUS CAESAR"],
    "tempest":        ["THE TEMPEST"],
    "winters_tale":   ["THE WINTER'S TALE",
                       "THE WINTER\u2019S TALE"],
    "cymbeline":      ["CYMBELINE"],
}

# ALL section titles that can appear as boundaries (plays + poems).
# Used to detect the END of each play section.
ALL_SECTION_TITLES = [
    "THE SONNETS",
    "A LOVER'S COMPLAINT",
    "A LOVER\u2019S COMPLAINT",
    "THE PASSIONATE PILGRIM",
    "THE PHOENIX AND THE TURTLE",
    "THE RAPE OF LUCRECE",
    "VENUS AND ADONIS",
    "ALL'S WELL THAT ENDS WELL",
    "ALL\u2019S WELL THAT ENDS WELL",
    "THE COMEDY OF ERRORS",
    "THE TRAGEDY OF CORIOLANUS",
    "CYMBELINE",
    "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK",
    "THE FIRST PART OF KING HENRY THE FOURTH",
    "THE SECOND PART OF KING HENRY THE FOURTH",
    "THE LIFE OF KING HENRY THE FIFTH",
    "THE FIRST PART OF HENRY THE SIXTH",
    "THE SECOND PART OF KING HENRY THE SIXTH",
    "THE THIRD PART OF KING HENRY THE SIXTH",
    "KING HENRY THE EIGHTH",
    "THE LIFE AND DEATH OF KING JOHN",
    "THE TRAGEDY OF JULIUS CAESAR",
    "THE TRAGEDY OF KING LEAR",
    "LOVE'S LABOUR'S LOST",
    "LOVE\u2019S LABOUR\u2019S LOST",
    "THE TRAGEDY OF MACBETH",
    "MEASURE FOR MEASURE",
    "THE MERCHANT OF VENICE",
    "THE MERRY WIVES OF WINDSOR",
    "A MIDSUMMER NIGHT'S DREAM",
    "A MIDSUMMER-NIGHT'S DREAM",
    "A MIDSUMMER NIGHT\u2019S DREAM",
    "A MIDSUMMER-NIGHT\u2019S DREAM",
    "MUCH ADO ABOUT NOTHING",
    "THE TRAGEDY OF OTHELLO, THE MOOR OF VENICE",
    "PERICLES, PRINCE OF TYRE",
    "THE TRAGEDY OF KING RICHARD THE SECOND",
    "KING RICHARD II",
    "RICHARD II",
    "THE TRAGEDY OF KING RICHARD THE THIRD",
    "THE LIFE AND DEATH OF RICHARD THE THIRD",
    "KING RICHARD THE THIRD",
    "KING RICHARD III",
    "RICHARD III",
    "THE TRAGEDY OF ROMEO AND JULIET",
    "THE TAMING OF THE SHREW",
    "THE TEMPEST",
    "THE LIFE OF TIMON OF ATHENS",
    "THE TRAGEDY OF TITUS ANDRONICUS",
    "THE HISTORY OF TROILUS AND CRESSIDA",
    "TWELFTH NIGHT; OR, WHAT YOU WILL",
    "THE TWO GENTLEMEN OF VERONA",
    "THE TWO NOBLE KINSMEN",
    "THE WINTER'S TALE",
    "THE WINTER\u2019S TALE",
]


def download_complete_works(dest: str = "data/complete_works.txt") -> str:
    """Download the Complete Works from Gutenberg."""
    path = Path(dest)
    if path.exists():
        print(f"Already downloaded: {path} ({path.stat().st_size:,} bytes)")
        return str(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {GUTENBERG_URL} ...")
    urllib.request.urlretrieve(GUTENBERG_URL, str(path))
    print(f"Saved: {path} ({path.stat().st_size:,} bytes)")
    return str(path)


def _find_all_section_positions(text: str, debug: bool = False) -> list[tuple[int, str]]:
    """
    Find ALL positions where a known section title appears on its own line.

    Returns sorted list of (position, title) tuples.
    A title "on its own line" means it's the only significant content on that line.
    """
    hits = []

    for title in ALL_SECTION_TITLES:
        # Search for the title on its own line (with optional leading/trailing whitespace)
        pattern = re.compile(
            r'^[ \t]*' + re.escape(title) + r'[ \t]*$',
            re.MULTILINE,
        )
        for match in pattern.finditer(text):
            hits.append((match.start(), title))

    # Sort by position
    hits.sort(key=lambda x: x[0])

    if debug:
        print(f"\n── Found {len(hits)} section title occurrences ──")
        for pos, title in hits:
            line_no = text[:pos].count('\n') + 1
            print(f"  Line {line_no:>6d}  pos {pos:>8d}  {title}")

    return hits


def _skip_toc_entries(hits: list[tuple[int, str]], text: str,
                      debug: bool = False) -> list[tuple[int, str]]:
    """
    Filter out Table of Contents entries. The TOC is near the beginning of the
    file and lists all titles in a compact block. Actual play sections start
    much later and have significant text between them.

    Strategy: For each title, if it appears multiple times, the FIRST occurrence
    is the TOC entry and the SECOND is the actual section header.
    If it appears only once, we check whether it's in the first ~5% of the file
    (likely a TOC) or further in (likely the actual section).
    """
    from collections import Counter

    title_counts = Counter(title for _, title in hits)

    # Group positions by title
    title_positions: dict[str, list[int]] = {}
    for pos, title in hits:
        title_positions.setdefault(title, []).append(pos)

    # For titles appearing 2+ times, keep the LAST occurrence
    # (first = TOC, last = actual section header)
    # For titles appearing once, keep it if it's past the first 5% of the file
    file_len = len(text)
    toc_cutoff = file_len * 0.03  # First 3% is likely TOC/preamble

    section_starts = []

    for title, positions in title_positions.items():
        if len(positions) >= 2:
            # Use the LAST occurrence (actual section, not TOC)
            actual_pos = positions[-1]
            section_starts.append((actual_pos, title))
            if debug:
                print(f"  {title}: {len(positions)} occurrences, using last at pos {actual_pos}")
        else:
            pos = positions[0]
            if pos > toc_cutoff:
                section_starts.append((pos, title))
                if debug:
                    print(f"  {title}: 1 occurrence at pos {pos} (past TOC cutoff {toc_cutoff:.0f})")
            else:
                if debug:
                    print(f"  {title}: 1 occurrence at pos {pos} — SKIPPED (in TOC region)")

    section_starts.sort(key=lambda x: x[0])
    return section_starts


def split_plays(source: str = "data/complete_works.txt",
                output_dir: str = "data",
                debug: bool = False) -> dict[str, str]:
    """
    Split the Complete Works into individual play files.

    Two-pass approach:
    1. Find ALL section title positions in the file, skipping TOC entries
    2. For each target play, start = its title position, end = next section's position

    Returns dict mapping play_key → file_path.
    """
    text = Path(source).read_text(encoding="utf-8-sig")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Pass 1: Find all section positions ──
    if debug:
        print("\n── Pass 1: Finding all section title positions ──")

    all_hits = _find_all_section_positions(text, debug=debug)

    if debug:
        print("\n── Filtering out TOC entries ──")

    section_starts = _skip_toc_entries(all_hits, text, debug=debug)

    if debug:
        print(f"\n── {len(section_starts)} actual section headers (post-TOC) ──")
        for pos, title in section_starts:
            line_no = text[:pos].count('\n') + 1
            print(f"  Line {line_no:>6d}  pos {pos:>8d}  {title}")

    # Find Gutenberg footer
    footer_pos = len(text)
    for fm in ["End of the Project Gutenberg", "*** END OF THE PROJECT",
               "End of Project Gutenberg"]:
        fp = text.find(fm)
        if fp != -1:
            footer_pos = min(footer_pos, fp)

    # ── Pass 2: Extract each target play ──
    results = {}

    for play_key, markers in PLAY_MARKERS.items():
        # Find which section corresponds to this play
        play_start = -1
        matched_title = None

        for pos, title in section_starts:
            if title in markers:
                play_start = pos
                matched_title = title
                break

        if play_start == -1:
            # Try case-insensitive / partial matching as fallback
            for pos, title in section_starts:
                for marker in markers:
                    if marker.lower() in title.lower() or title.lower() in marker.lower():
                        play_start = pos
                        matched_title = title
                        break
                if play_start != -1:
                    break

        if play_start == -1:
            # Last-resort fallback: search for ANY all-caps line containing
            # a distinctive keyword from the play title, past the TOC region.
            # This catches title variants we didn't anticipate.
            toc_end = int(len(text) * 0.03)
            distinctive_words = {
                "richard_iii": ["RICHARD"],
                "midsummer": ["MIDSUMMER"],
            }
            keywords = distinctive_words.get(play_key, [])
            for kw in keywords:
                # Find all-caps lines containing the keyword, past TOC
                pattern = re.compile(
                    r'^[ \t]*([A-Z][A-Z \t,;:\'\u2019.\-]+' + re.escape(kw) + r'[A-Z \t,;:\'\u2019.\-]*)[ \t]*$',
                    re.MULTILINE
                )
                candidates = []
                for m in pattern.finditer(text):
                    if m.start() > toc_end:
                        line_text = m.group(1).strip()
                        # Must look like a title (not a stage direction):
                        # roughly 10-60 chars, mostly uppercase letters
                        if 8 <= len(line_text) <= 80:
                            candidates.append((m.start(), line_text))
                if candidates:
                    # Use the first candidate (closest to expected position)
                    play_start = candidates[0][0]
                    matched_title = candidates[0][1]
                    # Also add it to section_starts for boundary detection
                    section_starts.append((play_start, matched_title))
                    section_starts.sort(key=lambda x: x[0])
                    print(f"  NOTE: Found '{matched_title}' via keyword fallback for {play_key}")
                    break

        if play_start == -1:
            print(f"  WARNING: Could not find section header for {play_key}")
            print(f"           Tried markers: {markers}")
            # Diagnostic: search for lines containing distinctive words
            toc_end = int(len(text) * 0.03)
            for marker in markers:
                # Find all occurrences of this exact marker anywhere in file
                for m_iter in re.finditer(re.escape(marker), text):
                    pos = m_iter.start()
                    region = "TOC" if pos < toc_end else "BODY"
                    line_start = text.rfind('\n', 0, pos) + 1
                    line_end = text.find('\n', pos)
                    full_line = text[line_start:line_end].strip()
                    print(f"           Found '{marker}' at pos {pos} [{region}]: \"{full_line}\"")
            continue

        # Find end = position of the NEXT section after this one
        play_end = footer_pos
        for pos, title in section_starts:
            if pos > play_start and title != matched_title:
                play_end = pos
                break

        play_text = text[play_start:play_end].strip()

        # Clean up: remove excessive blank lines
        play_text = re.sub(r'\n{4,}', '\n\n\n', play_text)

        out_path = out_dir / f"{play_key}.txt"
        out_path.write_text(play_text, encoding="utf-8")

        word_count = len(play_text.split())
        results[play_key] = str(out_path)
        print(f"  {play_key:20s}  {word_count:>7,} words  →  {out_path}")

    return results


if __name__ == "__main__":
    debug = "--debug" in sys.argv

    print("=" * 60)
    print("Shakespeare Play Downloader")
    print("=" * 60)

    cw_path = download_complete_works()
    print(f"\nSplitting into individual plays...")
    plays = split_plays(cw_path, debug=debug)
    print(f"\nDone! Extracted {len(plays)} plays.")

    # Sanity check: warn about suspicious sizes
    print("\n── Sanity Check ──")
    expected_ranges = {
        # Approximate word counts from Folger/other editions
        "midsummer": (14000, 20000), "much_ado": (18000, 24000),
        "twelfth_night": (17000, 22000), "merchant": (18000, 24000),
        "hamlet": (27000, 35000), "macbeth": (15000, 21000),
        "othello": (24000, 30000), "king_lear": (24000, 30000),
        "richard_iii": (27000, 33000), "henry_iv_1": (22000, 28000),
        "henry_v": (24000, 30000), "julius_caesar": (17000, 23000),
        "tempest": (14000, 19000), "winters_tale": (22000, 28000),
        "cymbeline": (24000, 30000),
    }

    for key, path in sorted(plays.items()):
        wc = len(Path(path).read_text(encoding="utf-8").split())
        lo, hi = expected_ranges.get(key, (10000, 35000))
        flag = ""
        if wc < lo * 0.7:
            flag = f" ⚠️  TOO SMALL (expected {lo:,}-{hi:,})"
        elif wc > hi * 1.3:
            flag = f" ⚠️  TOO LARGE (expected {lo:,}-{hi:,})"
        elif wc < lo or wc > hi:
            flag = f" ⚠  slightly off (expected {lo:,}-{hi:,})"
        print(f"  {key:20s}  {wc:>7,} words{flag}")
