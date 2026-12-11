"""Players that query only the compiled ReLU network: `RandomAgent` and `MinimaxAgent`.

Neither agent ever calls `rules.step` in Python: every candidate move, legality check,
win check, and draw check comes directly from batched forward passes through the network.
"""

import random

import numpy as np

from reluc import CompiledFunction


def expand_moves(compiled: CompiledFunction, board: tuple[int, ...], player: int) -> list[dict]:
    """Evaluate all 9 candidate moves in one batched neural network forward pass."""
    boards = np.tile(np.array(board, dtype=np.float32), (9, 1))
    players = np.full(9, player, dtype=np.float32)
    moves = np.arange(9, dtype=np.float32)
    out = compiled.network.run(
        compiled.pack_batch(board=boards, player=players, move=moves)
    )
    transitions = []
    for m in range(9):
        if int(round(float(out["legal"][m]))) == 1:
            next_board = tuple(int(round(float(out[f"board{i}"][m]))) for i in range(9))
            transitions.append(
                {
                    "move": m,
                    "board": next_board,
                    "player": int(round(float(out["player"][m]))),
                    "winner": int(round(float(out["winner"][m]))),
                    "draw": int(round(float(out["draw"][m]))),
                    "game_over": int(round(float(out["game_over"][m]))),
                }
            )
    return transitions


class RandomAgent:
    """Uniform random legal-move player using only the compiled ReLU network."""

    def __init__(self, compiled: CompiledFunction, rng: random.Random | None = None):
        self.compiled = compiled
        self.rng = rng or random.Random()

    def choose_move(self, board: list[int] | tuple[int, ...], player: int) -> int:
        transitions = expand_moves(self.compiled, tuple(board), player)
        if not transitions:
            raise ValueError("no legal moves available")
        return self.rng.choice(transitions)["move"]


class MinimaxAgent:
    """Exact depth-sensitive Minimax over the compiled Tic-Tac-Toe network."""

    def __init__(self, compiled: CompiledFunction, rng: random.Random | None = None):
        self.compiled = compiled
        self.rng = rng or random.Random()
        self._cache: dict[tuple[tuple[int, ...], int], int] = {}

    def _expand(self, board: tuple[int, ...], player: int) -> list[dict]:
        return expand_moves(self.compiled, board, player)

    def _value(self, board: tuple[int, ...], player: int, depth: int) -> int:
        """Minimax value from `player`'s perspective (+10 - depth for fast win, 0 draw, -10 + depth loss)."""
        key = (board, player)
        if key in self._cache:
            return self._cache[key]

        best = -100
        for t in self._expand(board, player):
            if t["game_over"]:
                if t["winner"] == player:
                    score = 10 - depth
                elif t["winner"] == 0:
                    score = 0
                else:
                    score = -10 + depth
            else:
                score = -self._value(t["board"], t["player"], depth + 1)
            if score > best:
                best = score
        self._cache[key] = best
        return best

    def choose_move(self, board: list[int] | tuple[int, ...], player: int) -> int:
        """Pick an optimal move for `player`, breaking ties randomly."""
        board_t = tuple(board)
        scored: list[tuple[int, int]] = []
        for t in self._expand(board_t, player):
            if t["game_over"]:
                score = 10 if t["winner"] == player else (0 if t["winner"] == 0 else -10)
            else:
                score = -self._value(t["board"], t["player"], 1)
            scored.append((score, t["move"]))
        if not scored:
            raise ValueError("no legal moves available")
        best_score = max(s for s, _ in scored)
        best_moves = [m for s, m in scored if s == best_score]
        return self.rng.choice(best_moves)
