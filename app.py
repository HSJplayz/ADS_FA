"""
app.py
======
Flask backend / entry point for AutoMind.

Wires together the data structures (Trie, BKTree, RBT) and exposes them
as a clean REST API that the frontend consumes.

Route map:
    GET  /               - serve index.html
    GET  /stats          - Trie and BKTree size statistics
    GET  /trie-node      - lazy-load one level of the Trie (for graph UI)
    GET  /graph-data     - letter co-occurrence graph (nodes + edges)
    GET  /rbt-viz        - full Red-Black Tree structure for visualisation
    GET  /session-status - whether a user is currently logged in

    POST /autocomplete   - {prefix, k}           - {suggestions, path, stats}
    POST /autocorrect    - {word, k, max_dist}   - {suggestions, dp_table, stats, ...}
    POST /login          - {username, password}  - {success, username, path}
    POST /register       - {username, password}  - {success, username, tree}
    POST /logout         - —                     - {success}
    POST /delete-user    - {username}            - {success, tree}
"""

import time

from flask import Flask, render_template, request, jsonify, session

from dataset import trie, bktree, word_freq, letter_frequency, letter_edges, bigram_freq
from structures import edit_distance
from auth import rbt_users, hash_password, save_users

app = Flask(__name__)
app.secret_key = 'automind-rbt-secret-2024'   # replace with env var in production


# =============================================================================
#  HELPERS
# =============================================================================

def _bad_request(message: str):
    """Shorthand for a 400 Bad Request response."""
    return jsonify({'error': message}), 400


# =============================================================================
#  STATIC / PAGE ROUTES
# =============================================================================

@app.route('/')
def index():
    """Serve the main single-page application."""
    return render_template('index.html')


# =============================================================================
#  DATA STRUCTURE STATS
# =============================================================================

@app.route('/stats')
def stats():
    """
    Return size and shape statistics for the Trie and BKTree.

    Trie stats require a DFS pass (fast — ~25k nodes).
    These numbers are displayed in the UI's 'Data Structures' info panel.
    """
    def _max_depth(node) -> int:
        """Recursive DFS to find the longest root-to-leaf path."""
        if not node.children:
            return 0
        return 1 + max(_max_depth(child) for child in node.children.values())

    # Count leaf nodes (nodes with no children) via iterative DFS
    leaf_count = 0
    stack = [trie.root]
    while stack:
        curr = stack.pop()
        if not curr.children:
            leaf_count += 1
        else:
            stack.extend(curr.children.values())

    total_chars = sum(len(w) for w in word_freq)

    return jsonify({
        'trie_nodes':  trie.node_count,
        'trie_edges':  trie.node_count - 1 if trie.node_count > 0 else 0,
        'trie_words':  trie.word_count,
        'bktree_size': bktree.size,
        'max_level':   _max_depth(trie.root),
        'leaf_nodes':  leaf_count,
        'root_nodes':  1,
        'total_chars': total_chars,
    })


# =============================================================================
#  TRIE GRAPH  
# =============================================================================

@app.route('/trie-node')
def trie_node():

    path = request.args.get('path', '').strip().lower()
    info = trie.get_children_info(path)

    if info is None:
        return jsonify({'error': f'Path not found: {path}'}), 404

    # Enrich each child with the bigram co-occurrence weight of this transition
    parent_char = path[-1] if path else ''
    for child in info['children']:
        bigram_weight = (
            bigram_freq.get((parent_char, child['char']), 0.0)
            if parent_char else 0.0
        )
        child['bigram_weight'] = round(bigram_weight, 4)

    return jsonify(info)


# =============================================================================
#  LETTER CO-OCCURRENCE GRAPH
# =============================================================================

@app.route('/graph-data')
def graph_data():
    """
    Return the letter co-occurrence graph for the header visualisation.

    Nodes : 26 letters, sized by their relative corpus frequency.
    Edges : letter-pair bigrams weighted by co-occurrence strength.
    """
    nodes = [
        {'id': ch, 'frequency': letter_frequency.get(ch, 0.0)}
        for ch in 'abcdefghijklmnopqrstuvwxyz'
    ]
    return jsonify({'nodes': nodes, 'edges': letter_edges})


# =============================================================================
#  AUTOCOMPLETE  (Trie)
# =============================================================================

@app.route('/autocomplete', methods=['POST'])
def autocomplete():
    """
    Return top-k word suggestions for a given prefix using the Trie.

    Request JSON:
        prefix (str) : the typed prefix
        k      (int) : max number of suggestions to return  [default: 10]

    Response JSON:
        suggestions : [{'word', 'frequency'}, ...]  sorted by frequency
        path        : trie traversal path data  (for UI animation)
        stats       : {'time_ms', 'matches', 'prefix_length'}
    """
    data   = request.get_json(force=True) or {}
    prefix = data.get('prefix', '').strip().lower()
    k      = int(data.get('k', 10))

    if not prefix:
        return jsonify({'suggestions': [], 'path': [], 'stats': {}})

    t0 = time.perf_counter()
    suggestions, path = trie.autocomplete(prefix, k)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return jsonify({
        'suggestions': suggestions,
        'path':        path,
        'stats': {
            'time_ms':       elapsed_ms,
            'matches':       len(suggestions),
            'prefix_length': len(prefix),
        },
    })


# =============================================================================
#  WORD EXISTS  (Trie)
# =============================================================================

@app.route('/word-exists', methods=['POST'])
def word_exists():
    """
    Fast O(n) check: is the given word in the Trie?

    Used by the frontend sentence-autocorrect layer to skip known valid words
    before running the expensive BKTree edit-distance search.

    Request JSON:
        word (str) : the word to look up

    Response JSON:
        exists (bool)
    """
    data = request.get_json(force=True) or {}
    word = data.get('word', '').strip().lower()
    if not word:
        return jsonify({'exists': False})
    exists = trie.search(word)   # returns True/False if Trie has .search()
    return jsonify({'exists': bool(exists)})


# =============================================================================
#  AUTOCORRECT  (BKTree + Edit Distance DP)
# =============================================================================

@app.route('/autocorrect', methods=['POST'])
def autocorrect():
    """
    Return top-k spelling corrections for a misspelled word using the BKTree.

    The BKTree prunes candidates via the triangle inequality on edit distance,
    returning only words within max_dist edits of the query.

    After finding candidates, the full DP table is computed for the best match
    and returned so the UI can animate the edit-distance grid.

    Request JSON:
        word     (str) : the misspelled word
        k        (int) : max suggestions to return           [default: 10]
        max_dist (int) : maximum edit distance to consider   [default:  2]

    Response JSON:
        suggestions  : [{'word', 'distance', 'frequency'}, ...]
        checked      : nodes examined during BK search  (for visualisation)
        pruned       : nodes skipped due to BK pruning  (for visualisation)
        dp_table     : full Levenshtein DP matrix for the best match
        dp_rows      : row headers (source word characters)
        dp_cols      : column headers (target word characters)
        best_match   : closest word found
        best_distance: edit distance to best match
        stats        : {'time_ms', 'nodes_visited', 'nodes_pruned', 'matches'}
    """
    data     = request.get_json(force=True) or {}
    word     = data.get('word', '').strip().lower()
    k        = int(data.get('k', 10))
    max_dist = int(data.get('max_dist', 2))

    if not word:
        return jsonify({
            'suggestions': [], 'checked': [], 'pruned': [],
            'dp_table': [], 'dp_rows': [], 'dp_cols': [],
            'best_match': None, 'stats': {},
        })

    t0 = time.perf_counter()
    suggestions, checked, pruned, bk_counts = bktree.search(word, max_dist=max_dist, k=k)

    # Attach corpus frequency to each suggestion for display
    for suggestion in suggestions:
        suggestion['frequency'] = word_freq.get(suggestion['word'], 1)

    # Build DP tables for ALL suggestions so the UI can preview them on hover
    dp_tables = {}
    for sug in suggestions[:k]:
        target = sug['word']
        _, table = edit_distance(word, target)
        dp_tables[target] = table

    # Build the full DP table for the top suggestion (used for the animated grid)
    best_match = suggestions[0]['word'] if suggestions else word
    best_dist, dp_table = edit_distance(word, best_match)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return jsonify({
        'suggestions':   suggestions[:k],
        'checked':       checked,
        'pruned':        pruned,
        'dp_table':      dp_table,                  # default for best_match
        'dp_tables':     dp_tables,                 # tables for all suggestions
        'dp_rows':       [''] + list(word),         # row headers (source word)
        'dp_cols':       [''] + list(best_match),   # col headers (target word)
        'best_match':    best_match,
        'best_distance': best_dist,
        'original_word': word,
        'stats': {
            'time_ms':       elapsed_ms,
            'nodes_visited': bk_counts['checked_count'],
            'nodes_pruned':  bk_counts['pruned_count'],
            'matches':       len(suggestions),
        },
    })


# =============================================================================
#  AUTHENTICATION ROUTES  (Red-Black Tree)
# =============================================================================

@app.route('/login', methods=['POST'])
def login():
    """
    Authenticate a user against the Red-Black Tree.

    The RBT is searched by username (O(log n)). If the node is found and
    the stored hash matches the hash of the submitted password, the user is
    logged in via a Flask session cookie.

    The traversal path through the RBT is returned so the UI can animate
    which nodes were visited during the binary search.

    Request JSON:
        username (str)
        password (str)

    Response JSON:
        success  (bool)
        username (str)                    — only on success
        path     (list of {username, color}) — RBT traversal path
        error    (str)                    — only on failure
    """
    data     = request.get_json(force=True) or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'success': False, 'error': 'Username and password required.'}), 400

    pw_hash = hash_password(password)
    node, path = rbt_users.search(username)

    # Serialise the traversal path for frontend visualisation
    path_info = [{'username': n.username, 'color': n.color} for n in path]

    if node and node.pw_hash == pw_hash:
        session['user'] = username
        return jsonify({'success': True, 'username': username, 'path': path_info})

    return jsonify({'success': False, 'error': 'Invalid username or password.', 'path': path_info})


@app.route('/register', methods=['POST'])
def register():
    """
    Register a new user by inserting them into the Red-Black Tree.

    The RBT self-balances after every insertion, maintaining O(log n) search.
    The updated tree is immediately persisted to disk and its structure
    is returned so the UI can animate the re-balancing.

    Validation:
        - Username: minimum 3 characters, must be unique.
        - Password: minimum 6 characters.

    Request JSON:
        username (str)
        password (str)

    Response JSON:
        success  (bool)
        username (str)     — only on success
        tree     (dict)    — updated RBT structure for visualisation
        error    (str)     — only on failure
    """
    data     = request.get_json(force=True) or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'success': False, 'error': 'Username and password required.'}), 400
    if len(username) < 3:
        return jsonify({'success': False, 'error': 'Username must be at least 3 characters.'}), 400
    if len(password) < 6:
        return jsonify({'success': False, 'error': 'Password must be at least 6 characters.'}), 400

    pw_hash  = hash_password(password)
    inserted = rbt_users.insert(username, pw_hash)

    if not inserted:
        return jsonify({'success': False, 'error': f'Username "{username}" already exists.'})

    save_users(rbt_users)
    return jsonify({'success': True, 'username': username, 'tree': rbt_users.to_viz_dict()})


@app.route('/logout', methods=['POST'])
def logout():
    """Clear the user's session cookie."""
    session.pop('user', None)
    return jsonify({'success': True})


@app.route('/delete-user', methods=['POST'])
def delete_user():
    """
    Delete a user account from the Red-Black Tree.

    Permission rules:
        - A user can always delete their own account.
        - The 'admin' user can delete any account.
        - No other cross-account deletions are permitted.

    After deletion, the tree is re-persisted. If the user deleted their own
    account, they are also logged out.

    Request JSON:
        username (str) : the account to delete

    Response JSON:
        success      (bool)
        tree         (dict)  — updated RBT structure
        self_deleted (bool)  — True if the user deleted their own account
        error        (str)   — only on failure
    """
    requester = session.get('user')
    if not requester:
        return jsonify({'success': False, 'error': 'Not logged in.'}), 401

    data   = request.get_json(force=True) or {}
    target = data.get('username', '').strip()

    if not target:
        return jsonify({'success': False, 'error': 'No username specified.'}), 400

    if requester != target and requester != 'admin':
        return jsonify({'success': False, 'error': 'Permission denied.'}), 403

    deleted = rbt_users.delete(target)
    if not deleted:
        return jsonify({'success': False, 'error': f'User "{target}" not found.'})

    save_users(rbt_users)

    self_deleted = (requester == target)
    if self_deleted:
        session.pop('user', None)   # log out if the user deleted themselves

    return jsonify({
        'success':      True,
        'tree':         rbt_users.to_viz_dict(),
        'self_deleted': self_deleted,
    })


# =============================================================================
#  RED-BLACK TREE VISUALISATION
# =============================================================================

@app.route('/rbt-viz')
def rbt_viz():
    """Return the full Red-Black Tree structure for frontend visualisation."""
    return jsonify(rbt_users.to_viz_dict())


# =============================================================================
#  SESSION STATUS
# =============================================================================

@app.route('/session-status')
def session_status():
    """Return whether a user is currently authenticated and their username."""
    user = session.get('user')
    return jsonify({'logged_in': user is not None, 'username': user})


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    app.run(debug=True, port=5000)
