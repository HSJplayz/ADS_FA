"""
app.py — Flask backend for AutoMind
Routes:
  GET  /              → serves index.html
  GET  /stats         → structure sizes
  GET  /graph-data    → letter co-occurrence graph (nodes + edges)
  POST /autocomplete  → {prefix, k}  → {suggestions, path, stats}
  POST /autocorrect   → {word, k}    → {suggestions, checked, pruned,
                                         dp_table, dp_rows, dp_cols,
                                         best_match, stats}
"""

import time
from flask import Flask, render_template, request, jsonify, session

from dataset import trie, bktree, word_freq, letter_frequency, letter_edges, bigram_freq
from structures import edit_distance
from auth import rbt_users, hash_password, save_users

app = Flask(__name__)
app.secret_key = 'automind-rbt-secret-2024'  # change in production


# ── helpers ──────────────────────────────────────────────────────────────────

def _bad_request(msg: str):
    return jsonify({'error': msg}), 400


# ── routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/stats')
def stats():
    # Compute max depth and leaves on the fly. Since it's only 25k nodes, DFS is fast.
    def get_max_depth(node):
        if not node.children:
            return 0
        return 1 + max(get_max_depth(child) for child in node.children.values())

    leaf_count = 0
    stack = [trie.root]
    while stack:
        curr = stack.pop()
        if not curr.children:
            leaf_count += 1
        else:
            stack.extend(curr.children.values())

    total_chars = sum(len(w) for w in word_freq.keys())

    return jsonify({
        'trie_nodes':  trie.node_count,
        'trie_edges':  trie.node_count - 1 if trie.node_count > 0 else 0,
        'trie_words':  trie.word_count,
        'bktree_size': bktree.size,
        'max_level':   get_max_depth(trie.root),
        'leaf_nodes':  leaf_count,
        'root_nodes':  1,
        'total_chars': total_chars,
    })


@app.route('/trie-node')
def trie_node():
    """
    Lazily loads one level of the Trie for the interactive graph.
    ?path=  (empty = root)
    Returns: {path, is_end, word, subtree_count, children[{char, is_end,
              frequency, word, subtree_count, has_children, child_count,
              bigram_weight}]}
    """
    path = request.args.get('path', '').strip().lower()
    info = trie.get_children_info(path)

    if info is None:
        return jsonify({'error': f'Path not found: {path}'}), 404

    # Attach bigram weight (parent_char -> child_char co-occurrence)
    parent_char = path[-1] if path else ''
    for child in info['children']:
        bw = bigram_freq.get((parent_char, child['char']), 0.0) if parent_char else 0.0
        child['bigram_weight'] = round(bw, 4)

    return jsonify(info)


@app.route('/graph-data')
def graph_data():
    """
    Returns letter co-occurrence graph for visualisation.
    Nodes: 26 letters with relative frequency sizes.
    Edges: bigram pairs weighted by corpus co-occurrence.
    """
    nodes = [
        {
            'id':        ch,
            'frequency': letter_frequency.get(ch, 0.0),
        }
        for ch in 'abcdefghijklmnopqrstuvwxyz'
    ]
    return jsonify({'nodes': nodes, 'edges': letter_edges})


@app.route('/autocomplete', methods=['POST'])
def autocomplete():
    data   = request.get_json(force=True) or {}
    prefix = data.get('prefix', '').strip().lower()
    k      = int(data.get('k', 10))

    if not prefix:
        return jsonify({'suggestions': [], 'path': [], 'stats': {}})

    t0 = time.perf_counter()
    suggestions, path = trie.autocomplete(prefix, k)
    elapsed = round((time.perf_counter() - t0) * 1000, 2)

    return jsonify({
        'suggestions': suggestions,
        'path':        path,
        'stats': {
            'time_ms':       elapsed,
            'matches':       len(suggestions),
            'prefix_length': len(prefix),
        },
    })


@app.route('/autocorrect', methods=['POST'])
def autocorrect():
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
    suggestions, checked, pruned = bktree.search(word, max_dist=max_dist, k=k)

    # Enrich suggestions with normalised frequency from dataset
    for s in suggestions:
        s['frequency'] = word_freq.get(s['word'], 1)

    # DP table for the best match (first suggestion, or word itself)
    best_match = suggestions[0]['word'] if suggestions else word
    best_dist, dp_table = edit_distance(word, best_match)

    elapsed = round((time.perf_counter() - t0) * 1000, 2)

    return jsonify({
        'suggestions':   suggestions[:k],
        'checked':       checked,
        'pruned':        pruned,
        'dp_table':      dp_table,
        'dp_rows':       [''] + list(word),        # row headers (source word)
        'dp_cols':       [''] + list(best_match),  # col headers (target word)
        'best_match':    best_match,
        'best_distance': best_dist,
        'stats': {
            'time_ms':       elapsed,
            'nodes_visited': len(checked),
            'nodes_pruned':  len(pruned),
            'matches':       len(suggestions),
        },
    })


# ── Auth Routes ──────────────────────────────────────────────────────────────

@app.route('/login', methods=['POST'])
def login():
    data     = request.get_json(force=True) or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'success': False, 'error': 'Username and password required.'}), 400

    pw_hash = hash_password(password)
    node, path = rbt_users.search(username)

    path_info = [{'username': n.username, 'color': n.color} for n in path]

    if node and node.pw_hash == pw_hash:
        session['user'] = username
        return jsonify({'success': True, 'username': username, 'path': path_info})
    else:
        return jsonify({'success': False, 'error': 'Invalid username or password.', 'path': path_info})


@app.route('/register', methods=['POST'])
def register():
    data     = request.get_json(force=True) or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'success': False, 'error': 'Username and password required.'}), 400
    if len(username) < 3:
        return jsonify({'success': False, 'error': 'Username must be at least 3 characters.'}), 400
    if len(password) < 6:
        return jsonify({'success': False, 'error': 'Password must be at least 6 characters.'}), 400

    pw_hash = hash_password(password)
    inserted = rbt_users.insert(username, pw_hash)

    if not inserted:
        return jsonify({'success': False, 'error': f'Username "{username}" already exists.'})

    save_users(rbt_users)
    tree_data = rbt_users.to_viz_dict()
    return jsonify({'success': True, 'username': username, 'tree': tree_data})


@app.route('/logout', methods=['POST'])
def logout():
    session.pop('user', None)
    return jsonify({'success': True})


@app.route('/delete-user', methods=['POST'])
def delete_user():
    """
    Delete a user from the RBT.
    Rules:
      - Any logged-in user can delete their OWN account.
      - 'admin' can delete ANY account.
    """
    requester = session.get('user')
    if not requester:
        return jsonify({'success': False, 'error': 'Not logged in.'}), 401

    data   = request.get_json(force=True) or {}
    target = data.get('username', '').strip()

    if not target:
        return jsonify({'success': False, 'error': 'No username specified.'}), 400

    # Permission check
    if requester != target and requester != 'admin':
        return jsonify({'success': False, 'error': 'Permission denied.'}), 403

    # Cannot delete admin via self-delete if it would leave tree empty (optional guard)
    deleted = rbt_users.delete(target)
    if not deleted:
        return jsonify({'success': False, 'error': f'User "{target}" not found.'})

    save_users(rbt_users)

    # If user deleted their own account, log them out
    if requester == target:
        session.pop('user', None)

    return jsonify({'success': True, 'tree': rbt_users.to_viz_dict(), 'self_deleted': requester == target})


@app.route('/rbt-viz')
def rbt_viz():
    """Returns full RBT structure for visualisation."""
    return jsonify(rbt_users.to_viz_dict())


@app.route('/session-status')
def session_status():
    user = session.get('user')
    return jsonify({'logged_in': user is not None, 'username': user})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
