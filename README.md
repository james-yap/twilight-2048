# reluc and compiled Tic-Tac-Toe

GitHub repository: https://github.com/james-yap/twilight-2048

COMP 3106 (Fall 2026) final project: `reluc`, a small compiler that turns a bounded subset of Python into an exact
feedforward ReLU neural network with no training and no runtime `if` or loop, used to compile the full rules of
Tic-Tac-Toe into 175 named, explainable ReLU neurons.

## Running it

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 and NumPy).

```sh
uv run ttt-play          # play Human (X) vs. compiled-network Minimax (O)
uv run ttt-play --gephi  # same, streaming live neuron activations to Gephi
uv run ttt-validate      # exhaustive check over all 5,478 reachable states (BFS) and all 354,294 inputs
uv run ttt-measure       # network size and 1,000 seeded games per Random / Minimax matchup
```

In the terminal game, press keys `0`–`8` to place `X` (matching `board0`..`board8`), `N` for a new game, and `Q` to
quit.

To watch the network in [Gephi](https://gephi.org/), start the game with `uv run ttt-play --gephi`. On startup, it
writes `tictactoe.gexf` in the repo root and attempts to clear any open Gephi workspace to 0. Open `tictactoe.gexf`
in Gephi, colour nodes by Appearance, Partition, `active` (with auto-apply), and start the Graph Streaming plugin's
Master Server. Every move streams updated `value` and `active` attributes to `http://localhost:8080/tictactoe`, and
`N` clears all nodes back to 0.

## Packages

- `src/reluc/`: the Python-AST-to-ReLU compiler (`net.py`, `gates.py`, `frontend.py`). See `src/reluc/README.md`.
- `src/tictactoe/`: Tic-Tac-Toe rules, compiled-network Minimax and Random players, exhaustive validation,
  benchmarks, and terminal/Gephi play (`rules.py`, `agents.py`, `validate.py`, `measure.py`, `play.py`). See
  `src/tictactoe/README.md`.
