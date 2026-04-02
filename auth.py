"""
auth.py — Red-Black Tree based authentication for AutoMind
Users are stored as nodes in a self-balancing Red-Black Tree.
Credentials are persisted to users.pkl via pickle.
If users.pkl does not exist, it is created with a default admin account.
"""

import os
import pickle
import hashlib

USERS_FILE = os.path.join(os.path.dirname(__file__), 'users.pkl')

RED   = 'RED'
BLACK = 'BLACK'


# ── RBT Node ────────────────────────────────────────────────────────────────

class RBTNode:
    def __init__(self, username: str, pw_hash: str):
        self.username  = username          # key
        self.pw_hash   = pw_hash           # hashed password
        self.color     = RED               # new nodes are always RED
        self.left      = None
        self.right     = None
        self.parent    = None

    def __repr__(self):
        return f"RBTNode({self.username!r}, {self.color})"


# ── Red-Black Tree ───────────────────────────────────────────────────────────

class RedBlackTree:
    """
    Red-Black Tree keyed on username (lexicographic order).
    Operations: insert, search, delete, to_list (in-order).
    All mutations maintain the 5 RBT invariants via rotations + recoloring.
    """

    def __init__(self):
        # Sentinel NIL node — all leaves point here
        self.NIL = RBTNode('', '')
        self.NIL.color = BLACK
        self.NIL.left  = None
        self.NIL.right = None
        self.root = self.NIL

    # ── Rotations ────────────────────────────────────────────────────────────

    def _left_rotate(self, x: RBTNode):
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

    def _right_rotate(self, x: RBTNode):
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

    # ── Insert ───────────────────────────────────────────────────────────────

    def insert(self, username: str, pw_hash: str) -> bool:
        """Insert a user. Returns False if username already exists."""
        node = RBTNode(username, pw_hash)
        node.left  = self.NIL
        node.right = self.NIL

        parent = None
        curr   = self.root

        while curr is not self.NIL:
            parent = curr
            if node.username < curr.username:
                curr = curr.left
            elif node.username > curr.username:
                curr = curr.right
            else:
                return False   # duplicate username

        node.parent = parent
        if parent is None:
            self.root = node
        elif node.username < parent.username:
            parent.left = node
        else:
            parent.right = node

        if node.parent is None:
            node.color = BLACK
            return True

        if node.parent.parent is None:
            return True

        self._fix_insert(node)
        return True

    def _fix_insert(self, k: RBTNode):
        while k.parent and k.parent.color == RED:
            if k.parent is k.parent.parent.right:
                u = k.parent.parent.left   # uncle
                if u.color == RED:         # Case 1
                    u.color            = BLACK
                    k.parent.color     = BLACK
                    k.parent.parent.color = RED
                    k = k.parent.parent
                else:
                    if k is k.parent.left: # Case 2
                        k = k.parent
                        self._right_rotate(k)
                    k.parent.color        = BLACK  # Case 3
                    k.parent.parent.color = RED
                    self._left_rotate(k.parent.parent)
            else:
                u = k.parent.parent.right  # uncle (mirror)
                if u.color == RED:         # Case 1 mirror
                    u.color               = BLACK
                    k.parent.color        = BLACK
                    k.parent.parent.color = RED
                    k = k.parent.parent
                else:
                    if k is k.parent.right: # Case 2 mirror
                        k = k.parent
                        self._left_rotate(k)
                    k.parent.color        = BLACK  # Case 3 mirror
                    k.parent.parent.color = RED
                    self._right_rotate(k.parent.parent)
            if k is self.root:
                break
        self.root.color = BLACK

    # ── Search ───────────────────────────────────────────────────────────────

    def search(self, username: str):
        """Returns (node, path) where path is list of nodes visited."""
        path = []
        curr = self.root
        while curr is not self.NIL and curr.username:
            path.append(curr)
            if username == curr.username:
                return curr, path
            elif username < curr.username:
                curr = curr.left
            else:
                curr = curr.right
        return None, path

    # ── Delete ───────────────────────────────────────────────────────────────

    def _transplant(self, u, v):
        if u.parent is None:
            self.root = v
        elif u is u.parent.left:
            u.parent.left = v
        else:
            u.parent.right = v
        v.parent = u.parent

    def _minimum(self, node):
        while node.left is not self.NIL:
            node = node.left
        return node

    def delete(self, username: str) -> bool:
        node, _ = self.search(username)
        if not node:
            return False
        self._delete_node(node)
        return True

    def _delete_node(self, z):
        y = z
        y_original_color = y.color
        if z.left is self.NIL:
            x = z.right
            self._transplant(z, z.right)
        elif z.right is self.NIL:
            x = z.left
            self._transplant(z, z.left)
        else:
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
        if y_original_color == BLACK:
            self._fix_delete(x)

    def _fix_delete(self, x):
        while x is not self.root and x.color == BLACK:
            if x is x.parent.left:
                w = x.parent.right
                if w.color == RED:
                    w.color        = BLACK
                    x.parent.color = RED
                    self._left_rotate(x.parent)
                    w = x.parent.right
                if w.left.color == BLACK and w.right.color == BLACK:
                    w.color = RED
                    x = x.parent
                else:
                    if w.right.color == BLACK:
                        w.left.color = BLACK
                        w.color      = RED
                        self._right_rotate(w)
                        w = x.parent.right
                    w.color        = x.parent.color
                    x.parent.color = BLACK
                    w.right.color  = BLACK
                    self._left_rotate(x.parent)
                    x = self.root
            else:
                w = x.parent.left
                if w.color == RED:
                    w.color        = BLACK
                    x.parent.color = RED
                    self._right_rotate(x.parent)
                    w = x.parent.left
                if w.right.color == BLACK and w.left.color == BLACK:
                    w.color = RED
                    x = x.parent
                else:
                    if w.left.color == BLACK:
                        w.right.color = BLACK
                        w.color       = RED
                        self._left_rotate(w)
                        w = x.parent.left
                    w.color        = x.parent.color
                    x.parent.color = BLACK
                    w.left.color   = BLACK
                    self._right_rotate(x.parent)
                    x = self.root
        x.color = BLACK

    # ── Serialisation ────────────────────────────────────────────────────────

    def to_list(self) -> list:
        """In-order traversal — returns list of (username, pw_hash, color)."""
        result = []
        self._inorder(self.root, result)
        return result

    def _inorder(self, node, result):
        if node is self.NIL or node.username == '':
            return
        self._inorder(node.left, result)
        result.append((node.username, node.pw_hash, node.color))
        self._inorder(node.right, result)

    def to_viz_dict(self) -> dict:
        """Returns tree structure for frontend visualisation (BFS order)."""
        if self.root is self.NIL:
            return {'nodes': [], 'edges': []}
        nodes, edges = [], []
        queue = [(self.root, None, 0, 0)]   # (node, parent_id, depth, pos)
        node_id = 0
        while queue:
            curr, pid, depth, pos = queue.pop(0)
            if curr is self.NIL or not curr.username:
                continue
            nid = node_id
            node_id += 1
            nodes.append({
                'id':       nid,
                'username': curr.username,
                'color':    curr.color,
                'depth':    depth,
            })
            if pid is not None:
                edges.append({'from': pid, 'to': nid})
            if curr.left  is not self.NIL:
                queue.append((curr.left,  nid, depth + 1, pos * 2))
            if curr.right is not self.NIL:
                queue.append((curr.right, nid, depth + 1, pos * 2 + 1))
        return {'nodes': nodes, 'edges': edges}


# ── Utility functions ─────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def _build_rbt_from_list(users_list: list) -> RedBlackTree:
    """Reconstruct RBT from flat list (preserves order, re-inserts one by one)."""
    rbt = RedBlackTree()
    for username, pw_hash, _ in users_list:
        rbt.insert(username, pw_hash)
    return rbt


# ── Persistence ──────────────────────────────────────────────────────────────

def load_users() -> RedBlackTree:
    """Load RBT from pickle. Creates default admin if file missing."""
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, 'rb') as f:
                users_list = pickle.load(f)
            print(f"[auth] Loaded {len(users_list)} user(s) from {USERS_FILE}")
            return _build_rbt_from_list(users_list)
        except Exception as e:
            print(f"[auth] WARNING: Could not load users.pkl ({e}), starting fresh.")

    # First run — create file with default admin
    rbt = RedBlackTree()
    rbt.insert('admin', hash_password('admin'))
    save_users(rbt)
    print(f"[auth] Created {USERS_FILE} with default admin (admin / admin)")
    return rbt


def save_users(rbt: RedBlackTree):
    """Persist RBT to pickle via in-order list."""
    with open(USERS_FILE, 'wb') as f:
        pickle.dump(rbt.to_list(), f)


# ── Module-level singleton ────────────────────────────────────────────────────

rbt_users: RedBlackTree = load_users()
