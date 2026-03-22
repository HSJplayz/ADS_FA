import heapq


# ─────────────────────────────────────────────────────────────────────────────
#  EDIT DISTANCE
# ─────────────────────────────────────────────────────────────────────────────

def edit_distance_fast(word1, word2):
    """
    Optimised Levenshtein distance — O(m*n) time, O(n) space.
    Used internally by BKTree (no table needed).
    """
    m, n = len(word1), len(word2)
    if m == 0:
        return n
    if n == 0:
        return m
    # Early exit: length difference alone guarantees minimum distance
    if abs(m - n) > 3:
        return abs(m - n)

    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[n]


def edit_distance(word1, word2):
    """
    Full Levenshtein with complete DP table returned.
    Used for visualisation (the animated grid in the UI).
    Returns: (distance, dp_table)
    """
    m, n = len(word1), len(word2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[m][n], dp


# ─────────────────────────────────────────────────────────────────────────────
#  TRIE
# ─────────────────────────────────────────────────────────────────────────────

class TrieNode:
    __slots__ = ['children', 'is_end', 'frequency', 'word', 'subtree_count']

    def __init__(self):
        self.children: dict = {}
        self.is_end: bool = False
        self.frequency: int = 0
        self.word: str | None = None
        self.subtree_count: int = 0   # words in subtree (set by compute_subtree_counts)


class Trie:
    def __init__(self):
        self.root = TrieNode()
        self.word_count = 0
        self.node_count = 1  # root counts as 1

    def insert(self, word: str, frequency: int):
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

    def compute_subtree_counts(self):
        """Post-order DFS — sets subtree_count on every node."""
        def _count(node: TrieNode) -> int:
            cnt = 1 if node.is_end else 0
            for child in node.children.values():
                cnt += _count(child)
            node.subtree_count = cnt
            return cnt
        _count(self.root)

    def get_children_info(self, path: str) -> dict | None:
        """
        Returns info about the node reached by 'path' and its children.
        path='' → root's children.
        Returns None if path is invalid.
        """
        node = self.root
        for ch in path:
            if ch not in node.children:
                return None
            node = node.children[ch]

        children = []
        for char, child in sorted(node.children.items()):
            children.append({
                'char':          char,
                'is_end':        child.is_end,
                'frequency':     child.frequency,
                'word':          child.word,
                'subtree_count': child.subtree_count,
                'has_children':  bool(child.children),
                'child_count':   len(child.children),
            })

        return {
            'path':          path,
            'is_end':        node.is_end,
            'word':          node.word,
            'subtree_count': node.subtree_count,
            'children':      children,
        }

    def autocomplete(self, prefix: str, k: int = 10):
        """
        Traverse to prefix end, collect top-k words by frequency.

        Returns:
            suggestions : list of {word, frequency}
            path_data   : list of {char, siblings, chosen} — one entry per
                          typed character, siblings = other letters available
                          at that same parent node (shown dimmed in the UI)
        """
        node = self.root
        path_data = []

        for char in prefix:
            # Record siblings at this level (other children of current node)
            siblings = sorted(node.children.keys())
            path_data.append({
                'char': char,
                'siblings': siblings,   # ALL options at this level
                'chosen': char,         # the one the user actually typed
                'valid': char in node.children
            })

            if char not in node.children:
                # Prefix not found — signal dead-end and stop
                return [], path_data

            node = node.children[char]

        # Mark whether the final node is a complete word
        if path_data:
            path_data[-1]['is_terminal'] = node.is_end

        # Iterative DFS to collect all words under this prefix node
        results = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.is_end:
                results.append((cur.frequency, cur.word))
            stack.extend(cur.children.values())

        top_k = heapq.nlargest(k, results, key=lambda x: x[0])
        suggestions = [{'word': w, 'frequency': f} for f, w in top_k]

        return suggestions, path_data


# ─────────────────────────────────────────────────────────────────────────────
#  BK-TREE
# ─────────────────────────────────────────────────────────────────────────────

class BKTreeNode:
    __slots__ = ['word', 'children']

    def __init__(self, word: str):
        self.word = word
        self.children: dict[int, 'BKTreeNode'] = {}


class BKTree:
    def __init__(self):
        self.root: BKTreeNode | None = None
        self.size = 0

    def insert(self, word: str):
        if self.root is None:
            self.root = BKTreeNode(word)
            self.size += 1
            return

        node = self.root
        while True:
            dist = edit_distance_fast(word, node.word)
            if dist == 0:
                return  # duplicate — skip
            if dist not in node.children:
                node.children[dist] = BKTreeNode(word)
                self.size += 1
                return
            node = node.children[dist]

    def search(self, word: str, max_dist: int = 2, k: int = 10):
        """
        BK-Tree search. Candidates with edit-dist <= max_dist are returned.
        Also tracks which nodes were checked vs pruned (for visualisation).

        Returns:
            suggestions : list of {word, distance, frequency}  — sorted by dist
            checked     : list of {word, distance}             — nodes examined
            pruned      : list of {word}                       — nodes skipped
        """
        if self.root is None:
            return [], [], []

        suggestions = []
        checked = []
        pruned = []

        stack = [self.root]

        while stack:
            node = stack.pop()
            dist = edit_distance_fast(word, node.word)
            checked.append({'word': node.word, 'distance': dist})

            if dist <= max_dist:
                suggestions.append({'word': node.word, 'distance': dist})

            # BK invariant: only descend into children whose stored distance
            # falls within [dist - max_dist, dist + max_dist]
            lo, hi = dist - max_dist, dist + max_dist
            for child_dist, child_node in node.children.items():
                if lo <= child_dist <= hi:
                    stack.append(child_node)
                else:
                    pruned.append({'word': child_node.word})

        # Sort by edit distance, then caller enriches with frequency
        suggestions.sort(key=lambda x: x['distance'])

        # Cap lists to keep JSON payload small
        return suggestions[:k], checked[:100], pruned[:100]
