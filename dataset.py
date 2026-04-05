"""
dataset.py
==========
Loads the word corpus and builds all data structures needed by AutoMind.

On first run, the CSV is read and processed, and the resulting structures
are serialised to cache.pkl so subsequent startups are near-instant.
On every run after that, the cache file is loaded directly.

Exports (used by app.py):
    trie             — Trie loaded with the top 10,000 words
    bktree           — BKTree loaded with the top  5,000 words
    word_freq        — dict[str, int]  : word → normalised rank-based frequency
    letter_frequency — dict[str, float]: char → normalised occurrence frequency
    letter_edges     — list[dict]      : significant letter-pair co-occurrence edges
    bigram_freq      — dict[tuple, float]: (char_a, char_b) → normalised weight
"""

import csv
import os
import time
import pickle

from structures import Trie, BKTree

# ---------------------------------------------------------------------------
#  File paths
# ---------------------------------------------------------------------------

_HERE  = os.path.dirname(__file__)
_CSV   = os.path.join(_HERE, 'unigram_freq.csv')
_CACHE = os.path.join(_HERE, 'cache.pkl')

# ---------------------------------------------------------------------------
#  Fast path: load pre-built structures from cache
# ---------------------------------------------------------------------------

if os.path.exists(_CACHE):
    print("[*] Loading data structures from cache.pkl ...", flush=True)
    _t0 = time.time()

    with open(_CACHE, 'rb') as _f:
        trie, bktree, word_freq, letter_frequency, letter_edges, bigram_freq = pickle.load(_f)

    print(f"[*] Cache loaded in {time.time() - _t0:.2f}s", flush=True)

# ---------------------------------------------------------------------------
#  Slow path: build everything from the raw CSV, then save to cache
# ---------------------------------------------------------------------------

else:

    # -----------------------------------------------------------------------
    #  Step 1 — Load and filter words from CSV
    #
    #  Rules:
    #    - Only pure alphabetic words (no numbers, hyphens, etc.)
    #    - Word length between 3 and 15 characters (inclusive)
    #    - Stop after collecting 10,000 qualifying words
    #    - The CSV is already sorted by frequency (most common first)
    # -----------------------------------------------------------------------

    print("[*] Loading words from unigram_freq.csv ...", flush=True)
    _t0  = time.time()
    _raw: list[tuple[str, int]] = []   # (word, raw_corpus_count)

    with open(_CSV, 'r', encoding='utf-8') as _f:
        _reader = csv.DictReader(_f)
        for _row in _reader:
            _word = _row['word'].strip().lower()
            try:
                _count = int(_row['count'])
            except ValueError:
                continue   # skip malformed rows

            if _word.isalpha() and 3 <= len(_word) <= 15:
                _raw.append((_word, _count))

            if len(_raw) >= 10_000:
                break   # we only need the top 10k

    print(f"  {len(_raw)} words loaded in {time.time() - _t0:.2f}s", flush=True)


    # -----------------------------------------------------------------------
    #  Step 2 — Normalise word frequencies  (rank-based, 1–10,000 scale)
    #
    #  Raw corpus counts span many orders of magnitude, making them
    #  unsuitable for direct comparison. Instead, we assign each word a
    #  rank-based score: rank 0 → frequency 10,000, rank 9,999 → frequency 1.
    #
    #  This keeps Trie heap comparisons meaningful and lets the frontend
    #  render frequency bars as simple percentages.
    # -----------------------------------------------------------------------

    word_freq: dict[str, int] = {
        word: max(1, 10_000 - rank)
        for rank, (word, _) in enumerate(_raw)
    }


    # -----------------------------------------------------------------------
    #  Step 3 — Compute letter frequencies  (for graph node sizes)
    #
    #  Each letter's frequency is the weighted sum of how often it appears
    #  across all words, weighted by each word's normalised frequency.
    #  Normalised to a 0.0–1.0 scale relative to the most common letter.
    # -----------------------------------------------------------------------

    print("[*] Computing letter statistics ...", flush=True)

    _letter_raw: dict[str, int] = {}
    for _word, _freq in word_freq.items():
        for _ch in _word:
            _letter_raw[_ch] = _letter_raw.get(_ch, 0) + _freq

    _max_lf = max(_letter_raw.values()) if _letter_raw else 1

    letter_frequency: dict[str, float] = {
        ch: round(cnt / _max_lf, 6)
        for ch, cnt in _letter_raw.items()
    }


    # -----------------------------------------------------------------------
    #  Step 4 — Compute letter bigram co-occurrences  (for graph edges)
    #
    #  For every adjacent pair of characters in every word, we accumulate
    #  a weighted co-occurrence count. Pairs below 1% of the maximum are
    #  discarded as noise.
    # -----------------------------------------------------------------------

    _bigram_raw: dict[tuple[str, str], int] = {}
    for _word, _freq in word_freq.items():
        for _i in range(len(_word) - 1):
            _pair = (_word[_i], _word[_i + 1])
            _bigram_raw[_pair] = _bigram_raw.get(_pair, 0) + _freq

    _max_co = max(_bigram_raw.values()) if _bigram_raw else 1

    # Only retain edges above 1% of the maximum (prune near-zero noise)
    letter_edges: list[dict] = [
        {'from': a, 'to': b, 'weight': round(cnt / _max_co, 6)}
        for (a, b), cnt in _bigram_raw.items()
        if cnt / _max_co > 0.01
    ]
    letter_edges.sort(key=lambda e: -e['weight'])

    # Fast lookup dict for individual bigram weights (used in /trie-node)
    bigram_freq: dict[tuple[str, str], float] = {
        (a, b): round(cnt / _max_co, 6)
        for (a, b), cnt in _bigram_raw.items()
    }

    print(f"  {len(letter_edges)} significant letter-pair edges", flush=True)


    # -----------------------------------------------------------------------
    #  Step 5 — Build the Trie  (all 10,000 words)
    #
    #  Each word is inserted with its normalised frequency so the Trie's
    #  heap-based autocomplete can rank results meaningfully.
    #  Subtree counts are computed after all insertions (single post-order DFS).
    # -----------------------------------------------------------------------

    print("[*] Building Trie ...", flush=True)
    _t1 = time.time()

    trie = Trie()
    for _word, _freq in word_freq.items():
        trie.insert(_word, _freq)

    trie.compute_subtree_counts()

    print(
        f"  Trie: {trie.node_count} nodes, {trie.word_count} words "
        f"({time.time() - _t1:.2f}s)",
        flush=True,
    )


    # -----------------------------------------------------------------------
    #  Step 6 — Build the BKTree  (top 5,000 words only)
    #
    #  The BKTree search is O(log n) on average but can degrade to O(n)
    #  in worst case. Using the top 5k words keeps search snappy while
    #  still covering the most commonly misspelled vocabulary.
    # -----------------------------------------------------------------------

    print("[*] Building BKTree ...", flush=True)
    _t2 = time.time()

    bktree = BKTree()
    _bktree_words = list(word_freq.keys())[:5_000]

    for _i, _word in enumerate(_bktree_words):
        bktree.insert(_word)
        if (_i + 1) % 1000 == 0:
            print(f"  ... {_i + 1}/5000", flush=True)

    print(f"  BKTree: {bktree.size} nodes ({time.time() - _t2:.2f}s)", flush=True)


    # -----------------------------------------------------------------------
    #  Step 7 — Serialise all structures to cache.pkl
    #
    #  Everything is pickled in a single tuple so next startup skips all
    #  of the above and loads in ~0.05 seconds instead of several seconds.
    # -----------------------------------------------------------------------

    print("[*] Saving structures to cache.pkl ...", flush=True)

    with open(_CACHE, 'wb') as _f:
        pickle.dump(
            (trie, bktree, word_freq, letter_frequency, letter_edges, bigram_freq),
            _f,
        )

    print(f"[*] All structures ready & cached! Total startup: {time.time() - _t0:.2f}s", flush=True)
