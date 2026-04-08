"""
structures.py
=============
Core data structure implementations for AutoMind.

Contents:
    - edit_distance_fast()  : O(n) space Levenshtein — used internally by BKTree
    - edit_distance()       : Full DP table Levenshtein — used for UI visualisation
    - TrieNode / Trie       : Prefix tree for autocompletion
    - BKTreeNode / BKTree   : Burkhard-Keller tree for autocorrection
"""

import heapq
from typing import Optional


# =============================================================================
#  EDIT DISTANCE  (Levenshtein)
# =============================================================================

def edit_distance_fast(word1: str, word2: str) -> int:
    """
    Compute Levenshtein distance between two words.

    Optimised variant — O(m*n) time, O(n) space.
    Keeps only two rows of the DP table at a time (no full matrix stored).
    Used internally by BKTree where only the final distance value is needed.

    Early-exit: if the length difference alone exceeds 3, we can skip
    the full computation and return the length difference directly.
    """
    m, n = len(word1), len(word2)

    if m == 0:
        return n
    if n == 0:
        return m

    # Pruning: length difference is a lower bound on edit distance
    if abs(m - n) > 3:
        return abs(m - n)

    prev = list(range(n + 1))

    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                curr[j] = prev[j - 1]          # characters match — no cost
            else:
                curr[j] = 1 + min(
                    prev[j],       # deletion
                    curr[j - 1],   # insertion
                    prev[j - 1],   # substitution
                )
        prev = curr

    return prev[n]


def edit_distance(word1: str, word2: str) -> tuple[int, list[list[int]]]:
    """
    Compute Levenshtein distance AND return the full DP table.

    O(m*n) time and space.
    Used for frontend visualisation — the animated grid shown in the UI.

    Returns:
        distance : final edit distance (bottom-right cell of the table)
        dp       : full (m+1) x (n+1) DP matrix for display
    """
    m, n = len(word1), len(word2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Base cases: distance from empty string
    for i in range(m + 1):
        dp[i][0] = i   # delete i characters from word1
    for j in range(n + 1):
        dp[0][j] = j   # insert j characters to reach word2

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]        # characters match
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],     # deletion
                    dp[i][j - 1],     # insertion
                    dp[i - 1][j - 1], # substitution
                )

    return dp[m][n], dp


# =============================================================================
#  TRIE  (Prefix Tree)
# =============================================================================

class TrieNode:
    """
    A single node in the Trie.

    Each node represents one character along a path from the root.
    If is_end is True, the path from root to  this node spells a complete word.

    Uses __slots__ to reduce per-node memory overhead across ~25k nodes.
    """

    __slots__ = ['children', 'is_end', 'frequency', 'word', 'subtree_count']

    def __init__(self):
        self.children: dict[str, 'TrieNode'] = {}
        self.is_end: bool = False
        self.frequency: int = 0          # only set when is_end is True
        self.word: Optional[str] = None  # full word stored at terminal nodes
        self.subtree_count: int = 0      # number of complete words in subtree


class Trie:
    """
    Prefix Tree (Trie) for fast autocompletion.

    - insert()               : add a word with its frequency
    - autocomplete()         : find top-k words matching a given prefix
    - compute_subtree_counts(): pre-compute word counts per subtree
    - get_children_info()    : expose trie structure for graph visualisation
    """

    def __init__(self):
        self.root = TrieNode()
        self.word_count: int = 0
        self.node_count: int = 1   # root is counted as the first node

    # -------------------------------------------------------------------------
    #  Insert
    # -------------------------------------------------------------------------

    def insert(self, word: str, frequency: int) -> None:
        """
        Insert a word into the Trie.

        Traverses character by character, creating nodes as needed.
        Marks the final node as a terminal (is_end = True) and stores
        the word's frequency for ranking in autocomplete results.
        """
        node = self.root

        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
                self.node_count += 1
            node = node.children[char]

        node.is_end = True
        node.frequency = frequency
        node.word = word
        self.word_count += 1

    # -------------------------------------------------------------------------
    #  Subtree Count (used by visualisation)
    # -------------------------------------------------------------------------

    def compute_subtree_counts(self) -> None:
        """
        Post-order DFS to set subtree_count on every node.

        subtree_count = number of complete words reachable from that node.
        Called once after all words are inserted (see dataset.py).
        """
        def _count(node: TrieNode) -> int:
            count = 1 if node.is_end else 0
            for child in node.children.values():
                count += _count(child)
            node.subtree_count = count
            return count

        _count(self.root)

    # -------------------------------------------------------------------------
    #  Autocomplete
    # -------------------------------------------------------------------------

    def autocomplete(self, prefix: str, k: int = 10) -> tuple[list[dict], list[dict]]:
        """
        Find the top-k words that start with the given prefix.

        Algorithm:
            1. Walk the Trie character by character along the prefix.
               If any character is missing, the prefix has no matches.
            2. From the prefix end-node, do an iterative DFS to collect
               all complete words in the subtree.
            3. Use a heap to extract the k highest-frequency words.

        Returns:
            suggestions : [{'word': str, 'frequency': int}, ...]
                          sorted by descending frequency
            path_data   : [{'char': str, 'siblings': list, 'chosen': str,
                            'valid': bool}, ...]
                          one entry per typed character, used by the UI to
                          animate the traversal path
        """
        node = self.root
        path_data = []

        # Walk the prefix, recording siblings at each level for the UI
        for char in prefix:
            siblings = sorted(node.children.keys())   # all options at this level
            path_data.append({
                'char':     char,
                'siblings': siblings,
                'chosen':   char,
                'valid':    char in node.children,
            })

            if char not in node.children:
                return [], path_data   # dead-end — no matches

            node = node.children[char]

        # Flag whether the prefix itself is a complete word
        if path_data:
            path_data[-1]['is_terminal'] = node.is_end

        # Collect all words under the prefix node via iterative DFS
        results: list[tuple[int, str]] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.is_end:
                results.append((cur.frequency, cur.word))
            stack.extend(cur.children.values())

        # Return top-k by frequency
        top_k = heapq.nlargest(k, results, key=lambda x: x[0])
        suggestions = [{'word': w, 'frequency': f} for f, w in top_k]

        return suggestions, path_data

    # -------------------------------------------------------------------------
    #  Search (existence check)
    # -------------------------------------------------------------------------

    def search(self, word: str) -> bool:
        """
        Check whether a complete word exists in the Trie.

        O(n) where n = len(word). Returns True only if the exact word is
        present (is_end == True at the terminal node).
        """
        node = self.root
        for char in word:
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_end

    # -------------------------------------------------------------------------
    #  Children Info (used by graph visualisation)
    # -------------------------------------------------------------------------

    def get_children_info(self, path: str) -> Optional[dict]:
        """
        Return metadata about the node at the end of 'path' and its children.

        Used by the interactive Trie graph — the frontend loads one level at
        a time (lazy expansion) by calling this with increasingly longer paths.

        Returns None if the path does not exist in the Trie.
        """
        node = self.root

        for char in path:
            if char not in node.children:
                return None
            node = node.children[char]

        children = [
            {
                'char':          char,
                'is_end':        child.is_end,
                'frequency':     child.frequency,
                'word':          child.word,
                'subtree_count': child.subtree_count,
                'has_children':  bool(child.children),
                'child_count':   len(child.children),
            }
            for char, child in sorted(node.children.items())
        ]

        return {
            'path':          path,
            'is_end':        node.is_end,
            'word':          node.word,
            'subtree_count': node.subtree_count,
            'children':      children,
        }


# =============================================================================
#  BK-TREE  (Burkhard-Keller Tree)
# =============================================================================

class BKTreeNode:
    """
    A single node in the BK-Tree.

    Each node stores a word. Its children are keyed by the edit distance
    between this node's word and the child's word at time of insertion.
    This is the BK-Tree invariant that enables metric space pruning.
    """

    __slots__ = ['word', 'children']

    def __init__(self, word: str):
        self.word = word
        self.children: dict[int, 'BKTreeNode'] = {}


class BKTree:
    """
    Burkhard-Keller Tree for efficient spelling correction (autocorrect).

    Based on the triangle inequality of edit distance:
        dist(query, candidate) >= |dist(query, node) - dist(node, candidate)|

    This allows large branches of the tree to be pruned during search,
    avoiding the need to compare the query against every word.

    - insert() : add a word to the tree
    - search() : find all words within edit distance max_dist of a query
    """

    def __init__(self):
        self.root: Optional[BKTreeNode] = None
        self.size: int = 0

    # -------------------------------------------------------------------------
    #  Insert
    # -------------------------------------------------------------------------

    def insert(self, word: str) -> None:
        """
        Insert a word into the BK-Tree.

        Places the word at the child position keyed by its edit distance
        from the current node. Duplicates are silently ignored.
        """
        if self.root is None:
            self.root = BKTreeNode(word)
            self.size += 1
            return

        node = self.root
        while True:
            dist = edit_distance_fast(word, node.word)

            if dist == 0:
                return   # duplicate word — skip

            if dist not in node.children:
                node.children[dist] = BKTreeNode(word)
                self.size += 1
                return

            node = node.children[dist]   # descend to child at this distance

    # -------------------------------------------------------------------------
    #  Search
    # -------------------------------------------------------------------------

    def search(
        self,
        query: str,
        max_dist: int = 2,
        k: int = 10,
    ) -> tuple[list[dict], list[dict], list[dict], dict]:
        """
        Find all words within edit distance max_dist of the query word.

        Pruning rule (BK invariant):
            For a node with stored distance d from its parent, only descend
            into children whose distance from the parent falls in the range
            [dist - max_dist, dist + max_dist], where dist is the distance
            from the query to the current node.

        Also tracks which nodes were visited vs pruned for UI visualisation.

        Returns:
            suggestions : [{'word': str, 'distance': int}, ...]  — sorted by dist
            checked     : [{'word': str, 'distance': int}, ...]  — nodes examined
            pruned      : [{'word': str}, ...]                   — nodes skipped
        """
        if self.root is None:
            return [], [], []

        suggestions: list[dict] = []
        checked:     list[dict] = []
        pruned:      list[dict] = []

        stack = [self.root]

        while stack:
            node = stack.pop()
            dist = edit_distance_fast(query, node.word)
            checked.append({'word': node.word, 'distance': dist})

            if dist <= max_dist:
                suggestions.append({'word': node.word, 'distance': dist})

            # Prune children outside the valid distance window
            lo = dist - max_dist
            hi = dist + max_dist
            for child_dist, child_node in node.children.items():
                if lo <= child_dist <= hi:
                    stack.append(child_node)
                else:
                    pruned.append({'word': child_node.word})

        # Sort by closest match first; caller enriches with corpus frequency
        suggestions.sort(key=lambda x: x['distance'])

        # Cap list sizes to keep the JSON response payload manageable
        return suggestions[:k], checked[:100], pruned[:100], {'checked_count': len(checked), 'pruned_count': len(pruned)}
