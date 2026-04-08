Project Coordination Notes    -HJ
(this file is mainly for internal coordination. if you pull the repo and see this, read through before changing anything so we dont break each others modules.)

HJ
Hrushikesh Jagtap 124B1B166
TK
Trijal Khade 124B1B187
IA
Ishan Ambhure 124B1B338
use these short prefix for each others names   -  HJ
General Idea

The project is basically a search helper system with three main parts working together.

autocomplete using a Trie
autocorrect using a BKTree
authentication using a Red Black Tree

each module is mostly independent but connected through the backend routes.

please avoid changing other modules unless necessary because everything is already wired together in app.py.

Repository Structure Reminder

app.py
main controller for requests and routing

structures.py
contains trie logic and bk tree logic

auth.py
contains the red black tree implementation for authentication

dataset.py
handles dataset loading and building the structures

frontend files handle UI rendering and suggestion box behaviour.

Tasks and Ownership

HJ is mainly responsible for    -TK

BKTree logic
Levenshtein distance optimization
frontend layout and css
autocomplete ranking adjustments

TK is mainly responsible for    -HJ

Red Black Tree implementation
authentication logic
Flask backend routing
REST api structure

IA is mainly responsible for    -HJ

TrieNode structure
prefix traversal logic
DFS autocomplete exploration
dataset mapping into trie

try to keep these responsibilities mostly separate so merge conflicts stay minimal.

Notes for IA (Trie work)     -TK

The TrieNode structure should store

children mapping
is_end flag
frequency value from dataset

important things

make sure prefix traversal is very fast
DFS should collect candidate words quickly
return words with frequency so ranking can happen later
 
for traversal logic     -HJ

prefix search
then DFS below node
collect words

something like

prefix node found
run dfs
collect words list

the ranking part will happen later using heap so just return results + frequency.

Notes for HJ (BKTree + frontend)     -IA

BKTree insertion logic should depend on Levenshtein distance.

each node will have children stored by distance values.

example structure

word root
child distance 1
child distance 2
child distance 3

search logic should use bounds pruning.

distance calculated
only explore nodes in valid distance range

this is important otherwise search will become slow with larger datasets.

also remember

we only inserted about 5k words into the BKTree from dataset to keep search latency low.

frontend tasks

autocomplete dropdown behaviour
scroll container styling
css layout fixes
make sure suggestion list renders smoothly.

Notes for TK (Backend + RBTree)      -HJ

authentication system must use the RBTree structure.

requirements

user insertion O(log n)
user lookup O(log n)
balanced tree always maintained

make sure rotations and color rules are correct.

passwords should never be stored raw.

flow should be

user signup
password hashed
stored in RBTree node

user login
search username
compare hashed password

Flask routes should handle

autocomplete request
autocorrect request
login request

and forward those requests to the correct module.

Dataset Handling

dataset.csv originally contains around 333k words.

we decided not to load everything because memory usage becomes huge and traversal slows down.   -HJ

current usage

10k words used to build Trie
5k words used to build BKTree

these are filtered high frequency words so suggestions stay relevant.

dataset.py should

load csv
extract word + frequency
insert words into structures
save built structures using pickle

this avoids rebuilding everything every time server starts.

Autocomplete Flow (important)       -IA

typing event triggered
request sent to backend
prefix received in app.py
Trie traversal moves to prefix node
DFS collects candidate words
heap ranking chooses top results
results sent back to frontend

suggestions should appear instantly while typing.

Autocorrect Flow

user submits full word
backend sends word to BKTree search
Levenshtein distance calculated
branch pruning reduces search space
closest matches returned

distance threshold should stay small to avoid heavy computation.

Things to keep stable

Trie insertion logic
BKTree distance pruning
RBTree balancing rules
Flask routing

if any of these change unexpectedly the system may break.

Future Improvements (optional ideas)

context based autocomplete
larger dataset support
better ranking based on usage history
faster spell correction algorithms

not required for current submission but could be mentioned if asked.

End of coordination notes.

If you pulled this update please check your module still works before pushing changes.