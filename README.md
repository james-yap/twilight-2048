# twilight-2048

COMP 3106 (Fall 2026) final project: a small version of the game 2048 whose rules are computed by a neural network
with hand-picked weights. No weight is learned. Every move runs the same network once, with no `if` and no loop
inside it.

The game: a 3 x 3 board, a 2 appears in a random empty cell after every move that changes the board, and the game is
won when a 128 appears or lost when no move is left.

## Running it

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 and NumPy).

```sh
uv run play       # play in the terminal
uv run validate   # the network against the plain rules, every line, every random number, 100,000 states
uv run measure    # the numbers in the report: network size, 1,000 games per player
```

In the game, the arrow keys or W A S D move the tiles. Under the board, a panel shows what the network computed
for the last move, read from its neurons: each line of the board as the network read it (position 0 at the edge the
tiles move toward), packed, merged and placed, with its points, and then where the new 2 went.

To watch the network in [Gephi](https://gephi.org/), start the game with `uv run play --gephi`. The first move writes
the whole network to `network.gexf` in the current folder: each neuron is a node in one column per depth, from the
inputs on the left to the outputs on the right, and each edge is a weight. Each node has its `value` for the move and
`active` (1 if the value isn't 0). Open the file in Gephi, colour the nodes by Appearance, Partition, `active`, and
turn on auto-apply. Then install the Graph Streaming plugin and start its Master Server (Streaming panel). Every later
move sends the new values to `http://localhost:8080/network` (Gephi names the workspace after the file), so the
colours show what fired on each move.

## Files

- `proposal/`: the project proposal (`main.typ`, compiled to `main.pdf`).
- `report/`: the final report (`report.typ`, compiled to `report.pdf`) and its figures.
- `measurements.txt`: the output of `uv run measure`, which the report quotes.
- `src/game2048/`: the code, in reading order:
  - `rules.py`: the rules in plain Python, about 100 lines. The network is checked against it.
  - `net.py`: a small library for writing a network by hand. Each neuron is `relu(w . x + b)` with weights we
    choose. `Builder.compile` packs the neurons into ordinary layers, `x = relu(W x + b)`, plus a linear output
    layer.
  - `gates.py`: the building blocks: AND, OR, NOT, "x == y", "x >= c" and "bit ? x : 0", each a few ReLU neurons.
  - `game.py`: the rules as a network, built from the building blocks.
  - `host.py`: the Python around the network. It turns a game into the network's inputs and back, draws the
    random number for each move, and starts new games. It never applies a rule.
  - `agents.py`: a random player and a 2-move expectiminimax player. Both use only the network to see what a
    move does.
  - `play.py`: the terminal game.
  - `validate.py`: the network against `rules.py` on every line, every random number and 100,000 random states.
  - `measure.py`: the measurements for the report.

## How the network works

A cell holds an exponent: 0 is empty, and e is the tile 2^e. Every value in the network is a small whole number,
so the network is exact, not approximately right.

1. **Every move is a move to the left.** The network reads each line in the order of the pressed arrow: moving
   down, line 1 is column 1 read from the bottom up. It can't branch on the arrow, so each value is a sum over the
   4 directions, gated by the arrow's input bit: only the pressed arrow's term isn't 0.
2. **Slide each line** (the same weights for every line): pack the tiles to the front, merge equal neighbours (the
   front pair first, each tile at most once), and pack again.
3. **Write the lines back** the same way, the other way around.
4. **Spawn a 2.** The host draws a whole number `slot` in 0..2519. The new 2 goes into the k-th empty cell, with
   k = slot * n // 2520 for n empty cells. 2520 is the least common multiple of 1..9, so every empty cell is equally
   likely. The network has no products, so it counts k with fixed thresholds on `slot`, one set for each n.

