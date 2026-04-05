"""
auth.py
=======
Red-Black Tree (RBT) based user authentication system for AutoMind.

The RBT stores user credentials (username + hashed password) as tree nodes,
ordered lexicographically by username. It self-balances after every insert
and delete using rotations and recolouring, guaranteeing O(log n) worst-case
performance for all operations.

Credentials are persisted to disk via pickle (users.pkl).
On first run, a default admin account is created automatically.

Contents:
    - RBTNode           : single tree node (username, pw_hash, color, pointers)
    - RedBlackTree      : full RBT with insert, search, delete, serialisation
    - hash_password()   : SHA-256 password hashing utility
    - load_users()      : load RBT from disk (or bootstrap with admin)
    - save_users()      : persist RBT to disk
    - rbt_users         : module-level singleton used by app.py
"""

import os
import pickle
import hashlib
from typing import Optional

# File path for persisted user credentials
USERS_FILE = os.path.join(os.path.dirname(__file__), 'users.pkl')

# Node colour constants
RED   = 'RED'
BLACK = 'BLACK'


# =============================================================================
#  RBT NODE
# =============================================================================

class RBTNode:
    """
    A single node in the Red-Black Tree.

    Stores one user's credentials and maintains the standard BST pointers
    (left, right, parent) plus a colour attribute for RBT balancing.
    New nodes are always inserted as RED (per RBT convention).
    """

    def __init__(self, username: str, pw_hash: str):
        self.username: str          = username    # BST key (lexicographic order)
        self.pw_hash:  str          = pw_hash     # SHA-256 hashed password
        self.color:    str          = RED          # always RED at insertion
        self.left:     Optional['RBTNode'] = None
        self.right:    Optional['RBTNode'] = None
        self.parent:   Optional['RBTNode'] = None

    def __repr__(self) -> str:
        return f"RBTNode({self.username!r}, {self.color})"


# =============================================================================
#  RED-BLACK TREE
# =============================================================================

class RedBlackTree:
    """
    Self-balancing Binary Search Tree keyed on username (lexicographic order).

    Maintains five RBT invariants after every mutation:
        1. Every node is RED or BLACK.
        2. The root is always BLACK.
        3. Every NIL leaf is BLACK.
        4. RED nodes can only have BLACK children (no two consecutive reds).
        5. Every path from root to a NIL leaf has the same number of BLACK nodes.

    These invariants guarantee the tree height is O(log n), ensuring all
    operations (insert, search, delete) run in O(log n) worst-case time.

    A single shared NIL sentinel node is used for all leaf pointers to
    simplify boundary checks throughout the algorithm.

    Public API:
        insert(username, pw_hash) -> bool
        search(username)          -> (node | None, path)
        delete(username)          -> bool
        to_list()                 -> [(username, pw_hash, color), ...]
        to_viz_dict()             -> {'nodes': [...], 'edges': [...]}
    """

    def __init__(self):
        # Sentinel NIL node — represents all null leaves
        self.NIL = RBTNode('', '')
        self.NIL.color = BLACK
        self.NIL.left  = None
        self.NIL.right = None
        self.root: RBTNode = self.NIL

    # =========================================================================
    #  Rotations
    # =========================================================================

    def _left_rotate(self, x: RBTNode) -> None:
        """
        Left rotation around node x.

        Before:   x               After:   y
                   \\                       / \\
                    y          →          x   yr
                   / \\                   / \\
                  yl  yr                xl  yl
        """
        y = x.right
        x.right = y.left

        if y.left is not self.NIL:
            y.left.parent = x

        y.parent = x.parent

        if x.parent is None:
            self.root = y
        elif x is x.parent.left:
            x.parent.left = y
        else:
            x.parent.right = y

        y.left   = x
        x.parent = y

    def _right_rotate(self, x: RBTNode) -> None:
        """
        Right rotation around node x (mirror image of left rotation).

        Before:     x             After:   y
                   /                       / \\
                  y           →          yl   x
                 / \\                        / \\
                yl  yr                     yr  xr
        """
        y = x.left
        x.left = y.right

        if y.right is not self.NIL:
            y.right.parent = x

        y.parent = x.parent

        if x.parent is None:
            self.root = y
        elif x is x.parent.right:
            x.parent.right = y
        else:
            x.parent.left = y

        y.right  = x
        x.parent = y

    # =========================================================================
    #  Insert
    # =========================================================================

    def insert(self, username: str, pw_hash: str) -> bool:
        """
        Insert a new user into the Red-Black Tree.

        Steps:
            1. Standard BST insert to find the correct position.
            2. Attach the new RED node to its parent.
            3. Call _fix_insert to restore RBT invariants if violated.

        Returns False if the username already exists (no duplicates allowed).
        """
        new_node = RBTNode(username, pw_hash)
        new_node.left  = self.NIL
        new_node.right = self.NIL

        parent = None
        curr   = self.root

        # Standard BST traversal to find insertion point
        while curr is not self.NIL:
            parent = curr
            if new_node.username < curr.username:
                curr = curr.left
            elif new_node.username > curr.username:
                curr = curr.right
            else:
                return False   # username already exists

        # Link new node into the tree
        new_node.parent = parent
        if parent is None:
            self.root = new_node          # tree was empty
        elif new_node.username < parent.username:
            parent.left = new_node
        else:
            parent.right = new_node

        # Root node is always BLACK (invariant 2)
        if new_node.parent is None:
            new_node.color = BLACK
            return True

        # If grandparent is missing, no fix needed (single-level tree)
        if new_node.parent.parent is None:
            return True

        self._fix_insert(new_node)
        return True

    def _fix_insert(self, k: RBTNode) -> None:
        """
        Restore RBT invariants after inserting node k (which starts as RED).

        Three cases are handled depending on the uncle's colour:
            Case 1 — Uncle is RED:    recolour parent, uncle, and grandparent.
            Case 2 — Uncle is BLACK, k is an inner child: rotate to Case 3.
            Case 3 — Uncle is BLACK, k is an outer child: rotate + recolour.

        Each case is mirrored for left and right subtrees.
        """
        while k.parent and k.parent.color == RED:

            if k.parent is k.parent.parent.right:
                uncle = k.parent.parent.left

                if uncle.color == RED:
                    # Case 1: uncle is red — recolour and move up
                    uncle.color               = BLACK
                    k.parent.color            = BLACK
                    k.parent.parent.color     = RED
                    k = k.parent.parent

                else:
                    if k is k.parent.left:
                        # Case 2: k is inner child — rotate to align for Case 3
                        k = k.parent
                        self._right_rotate(k)

                    # Case 3: k is outer child — rotate and recolour
                    k.parent.color            = BLACK
                    k.parent.parent.color     = RED
                    self._left_rotate(k.parent.parent)

            else:
                uncle = k.parent.parent.right   # mirror side

                if uncle.color == RED:
                    # Case 1 mirror
                    uncle.color               = BLACK
                    k.parent.color            = BLACK
                    k.parent.parent.color     = RED
                    k = k.parent.parent

                else:
                    if k is k.parent.right:
                        # Case 2 mirror
                        k = k.parent
                        self._left_rotate(k)

                    # Case 3 mirror
                    k.parent.color            = BLACK
                    k.parent.parent.color     = RED
                    self._right_rotate(k.parent.parent)

            if k is self.root:
                break

        self.root.color = BLACK   # invariant 2: root must be BLACK

    # =========================================================================
    #  Search
    # =========================================================================

    def search(self, username: str) -> tuple[Optional[RBTNode], list[RBTNode]]:
        """
        Standard BST search on username (O(log n) due to RBT balance).

        Returns:
            node : the matching RBTNode, or None if not found
            path : list of all nodes visited during traversal
                   (used by the frontend to animate the search path)
        """
        path: list[RBTNode] = []
        curr = self.root

        while curr is not self.NIL and curr.username:
            path.append(curr)
            if username == curr.username:
                return curr, path
            curr = curr.left if username < curr.username else curr.right

        return None, path

    # =========================================================================
    #  Delete
    # =========================================================================

    def _transplant(self, u: RBTNode, v: RBTNode) -> None:
        """
        Replace subtree rooted at u with subtree rooted at v.
        Updates the parent pointer of v accordingly.
        """
        if u.parent is None:
            self.root = v
        elif u is u.parent.left:
            u.parent.left = v
        else:
            u.parent.right = v
        v.parent = u.parent

    def _minimum(self, node: RBTNode) -> RBTNode:
        """Return the leftmost (minimum) node in the subtree."""
        while node.left is not self.NIL:
            node = node.left
        return node

    def delete(self, username: str) -> bool:
        """
        Delete a user from the tree by username.
        Returns False if the user is not found.
        """
        node, _ = self.search(username)
        if not node:
            return False
        self._delete_node(node)
        return True

    def _delete_node(self, z: RBTNode) -> None:
        """
        Core RBT deletion algorithm.

        Three structural cases:
            - z has no left child  : replace z with its right child.
            - z has no right child : replace z with its left child.
            - z has two children   : replace z with its in-order successor,
                                     then delete the successor from its
                                     original position.

        If the removed/moved node was BLACK, call _fix_delete to restore
        the black-height invariant.
        """
        y = z
        y_original_color = y.color

        if z.left is self.NIL:
            # No left child — splice out z, replace with right child
            x = z.right
            self._transplant(z, z.right)

        elif z.right is self.NIL:
            # No right child — splice out z, replace with left child
            x = z.left
            self._transplant(z, z.left)

        else:
            # Two children — find in-order successor (minimum of right subtree)
            y = self._minimum(z.right)
            y_original_color = y.color
            x = y.right

            if y.parent is z:
                x.parent = y
            else:
                self._transplant(y, y.right)
                y.right = z.right
                y.right.parent = y

            self._transplant(z, y)
            y.left = z.left
            y.left.parent = y
            y.color = z.color

        # Fix black-height violation if a BLACK node was removed
        if y_original_color == BLACK:
            self._fix_delete(x)

    def _fix_delete(self, x: RBTNode) -> None:
        """
        Restore RBT invariants after deleting a BLACK node.

        An extra "black" charge is pushed onto x until it reaches the root
        or a RED node (which absorbs the extra black by turning BLACK).

        Four cases (each mirrored left/right):
            Case 1: sibling is RED        → rotate to get a BLACK sibling.
            Case 2: sibling's children are both BLACK → recolour and move up.
            Case 3: sibling's far child is BLACK      → rotate to reach Case 4.
            Case 4: sibling's far child is RED        → rotate, recolour, done.
        """
        while x is not self.root and x.color == BLACK:

            if x is x.parent.left:
                sibling = x.parent.right

                if sibling.color == RED:
                    # Case 1: sibling is RED
                    sibling.color  = BLACK
                    x.parent.color = RED
                    self._left_rotate(x.parent)
                    sibling = x.parent.right

                if sibling.left.color == BLACK and sibling.right.color == BLACK:
                    # Case 2: sibling's children are both BLACK
                    sibling.color = RED
                    x = x.parent

                else:
                    if sibling.right.color == BLACK:
                        # Case 3: sibling's far child is BLACK
                        sibling.left.color = BLACK
                        sibling.color      = RED
                        self._right_rotate(sibling)
                        sibling = x.parent.right

                    # Case 4: sibling's far child is RED
                    sibling.color      = x.parent.color
                    x.parent.color     = BLACK
                    sibling.right.color = BLACK
                    self._left_rotate(x.parent)
                    x = self.root

            else:
                sibling = x.parent.left   # mirror side

                if sibling.color == RED:
                    # Case 1 mirror
                    sibling.color  = BLACK
                    x.parent.color = RED
                    self._right_rotate(x.parent)
                    sibling = x.parent.left

                if sibling.right.color == BLACK and sibling.left.color == BLACK:
                    # Case 2 mirror
                    sibling.color = RED
                    x = x.parent

                else:
                    if sibling.left.color == BLACK:
                        # Case 3 mirror
                        sibling.right.color = BLACK
                        sibling.color       = RED
                        self._left_rotate(sibling)
                        sibling = x.parent.left

                    # Case 4 mirror
                    sibling.color      = x.parent.color
                    x.parent.color     = BLACK
                    sibling.left.color = BLACK
                    self._right_rotate(x.parent)
                    x = self.root

        x.color = BLACK   # absorb the extra black

    # =========================================================================
    #  Serialisation  (for persistence and visualisation)
    # =========================================================================

    def to_list(self) -> list[tuple[str, str, str]]:
        """
        In-order traversal — returns all users as a sorted flat list.
        Used to serialise the tree to disk (users.pkl).

        Returns:
            [(username, pw_hash, color), ...]
        """
        result: list[tuple[str, str, str]] = []
        self._inorder(self.root, result)
        return result

    def _inorder(self, node: RBTNode, result: list) -> None:
        """Recursive in-order traversal helper."""
        if node is self.NIL or not node.username:
            return
        self._inorder(node.left, result)
        result.append((node.username, node.pw_hash, node.color))
        self._inorder(node.right, result)

    def to_viz_dict(self) -> dict:
        """
        BFS traversal to produce a node/edge list for frontend visualisation.

        Returns:
            {
              'nodes': [{'id', 'username', 'color', 'depth'}, ...],
              'edges': [{'from', 'to'}, ...]
            }
        """
        if self.root is self.NIL:
            return {'nodes': [], 'edges': []}

        nodes: list[dict] = []
        edges: list[dict] = []
        queue = [(self.root, None, 0)]   # (node, parent_id, depth)
        node_id = 0

        while queue:
            curr, parent_id, depth = queue.pop(0)

            if curr is self.NIL or not curr.username:
                continue

            current_id = node_id
            node_id += 1

            nodes.append({
                'id':       current_id,
                'username': curr.username,
                'color':    curr.color,
                'depth':    depth,
            })

            if parent_id is not None:
                edges.append({'from': parent_id, 'to': current_id})

            if curr.left  is not self.NIL:
                queue.append((curr.left,  current_id, depth + 1))
            if curr.right is not self.NIL:
                queue.append((curr.right, current_id, depth + 1))

        return {'nodes': nodes, 'edges': edges}


# =============================================================================
#  UTILITY FUNCTIONS
# =============================================================================

def hash_password(password: str) -> str:
    """Return the SHA-256 hex digest of the given password."""
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def _build_rbt_from_list(users_list: list[tuple[str, str, str]]) -> RedBlackTree:
    """
    Reconstruct a RedBlackTree from a flat [(username, pw_hash, color)] list.
    Colours from the list are ignored — the tree self-assigns colours on insert.
    """
    rbt = RedBlackTree()
    for username, pw_hash, _ in users_list:
        rbt.insert(username, pw_hash)
    return rbt


# =============================================================================
#  PERSISTENCE
# =============================================================================

def load_users() -> RedBlackTree:
    """
    Load the user RedBlackTree from disk.

    If users.pkl exists, deserialise and reconstruct the RBT.
    If the file is missing or corrupt, bootstrap a fresh tree with a
    default admin account (username: 'admin', password: 'admin').
    """
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, 'rb') as f:
                users_list = pickle.load(f)
            print(f"[auth] Loaded {len(users_list)} user(s) from {USERS_FILE}")
            return _build_rbt_from_list(users_list)
        except Exception as e:
            print(f"[auth] WARNING: Could not load users.pkl ({e}), starting fresh.")

    # First run — create the file with a default admin account
    rbt = RedBlackTree()
    rbt.insert('admin', hash_password('admin'))
    save_users(rbt)
    print(f"[auth] Created {USERS_FILE} with default admin (admin / admin)")
    return rbt


def save_users(rbt: RedBlackTree) -> None:
    """Persist the RBT to disk as a flat in-order list via pickle."""
    with open(USERS_FILE, 'wb') as f:
        pickle.dump(rbt.to_list(), f)


# =============================================================================
#  MODULE-LEVEL SINGLETON
# =============================================================================

# Loaded once at import time; shared across all Flask request handlers in app.py
rbt_users: RedBlackTree = load_users()
