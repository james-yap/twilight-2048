# tictactoe

Tic-Tac-Toe whose rules are written once in plain Python and compiled by `reluc` into an exact feedforward ReLU neural
network (11 inputs, 175 ReLU neurons across 15 hidden layers, 307 copy neurons, 997 nonzero parameters, 14 outputs).

The board holds 9 cells in row-major order (`0` empty, `1` X, `2` O). Every move in the game — both yours and the
computer's — is computed by the compiled network, with no `if` and no loop inside the rules.

## Running it

Needs [uv](https://docs.astral.sh/uv/) (Python 3.13 and NumPy).

```sh
uv run ttt-play          # play Human (X) vs. compiled-network Minimax (O)
uv run ttt-play --gephi  # same, streaming live neuron activations to Gephi
uv run ttt-validate      # exhaustive check over all 5,478 reachable states and all 354,294 inputs
uv run ttt-measure       # network size and 1,000 games per Random / Minimax matchup
uv run ttt-docs          # regenerate docs/reluc.html from the live compiled AST and network
```

In the game, press keys `0`–`8` to place `X`, `N` for a new game, and `Q` to quit.

To watch the network in [Gephi](https://gephi.org/), start the game with `uv run ttt-play --gephi`. On startup, it
writes `tictactoe.gexf` in the repo root and attempts to clear any already-open Gephi workspace to 0. Each input,
neuron and output is a node in one column per depth, from inputs on the left to outputs on the right, and each edge
carries its signed weight. Open `tictactoe.gexf` (or a saved `.gephi` project) in Gephi, colour the nodes by
Appearance, Partition, `active`, and turn on auto-apply. Then start the Graph Streaming plugin's Master Server
(Streaming panel). Every move (starting with move 1) sends updated `value` and `active` attributes to
`http://localhost:8080/tictactoe`, and `N` resets all nodes to 0.

## Files

In reading order:

- `rules.py`: `step(board, player, move)` in plain Python, plus `compile_game()` which passes `step` directly to
  `reluc.compile_fn`. Running `step` directly is the reference oracle.
- `agents.py`: `RandomAgent` and an exact Minimax opponent (`MinimaxAgent`). Neither calls `rules.step`; every
  candidate move, legality check, win check and draw check comes from batched forward passes of the compiled network.
- `validate.py`: mathematical exhaustive verification against `rules.step` on all 5,478 reachable states (49,302
  state–move pairs) and the entire finite input domain (3^9 * 2 * 9 = 354,294 inputs).
- `measure.py`: prints network size, per-stage neuron counts and 1,000 seeded games for each Random / Minimax matchup.
- `play.py`: the terminal Human vs. Computer game and live Gephi streaming.
- `docs.py`: generates `docs/reluc.html`, a live reference showing the Python subset, gate formulas, input/output
  mappings, statement-to-neuron breakdown, parsed AST tree, layer shapes and worked traces.

## How the network works

`compile_game()` walks the AST of `rules.step` and lowers its four stages automatically:

1. **Check whether the game was already over.** Unrolls the 8 winning lines for `X` and `O` (each `any(...)` compiles
   to a single 8-input OR neuron) and counts empty squares with `sum(board[i] == 0 ...)`. `o_won_before` reuses the
   `board[i] - 1` neurons already built for `x_won_before`.
2. **Check legality.** Evaluates `board[move] == 0` using cached `move == k` indicator bits (`k = 0..8`) and gates it
   with `not was_over`.
3. **Apply the move.** Copies `board` and lowers `if legal: next_board[move] = player` into one `mux` per square,
   reusing the same `move == k` bits. Illegal moves leave every square unchanged.
4. **Compute the new state.** Re-evaluates `x_wins`, `o_wins`, `winner`, `draw`, `game_over`, and flips `next_player`
   (`3 - player`) only when `legal and not game_over`.
