"""The host: the plain Python around the network.

It turns a game state into the network's inputs, runs the network, and reads the outputs back. It draws the random
slot for each move and starts new games, but it never applies a rule itself.
"""

import numpy as np

from game2048 import game
from game2048 import rules
from game2048.rules import CELLS, DIRECTIONS, SIZE, SLOTS


def network_inputs(boards, scores, directions, slots):
    """The network's input arrays for a batch of states."""
    boards = np.array(boards, dtype=np.float32).reshape(-1, CELLS)
    inputs = {f"board{c}": boards[:, c] for c in range(CELLS)}
    inputs["score"] = np.array(scores, dtype=np.float32)
    for d in DIRECTIONS:
        inputs[f"key_{d}"] = np.array([float(x == d) for x in directions], dtype=np.float32)
    inputs["slot"] = np.array(slots, dtype=np.float32)
    return inputs


def read_outputs(out, i=0):
    """Example i of a batch of network outputs, as whole numbers."""
    return {
        "board": tuple(int(out[f"board{c}"][i]) for c in range(CELLS)),
        "score": int(out["score"][i]),
        "changed": int(out["changed"][i]),
        "won": int(out["won"][i]),
        "game_over": int(out["game_over"][i]),
        "after": tuple(int(out[f"after{c}"][i]) for c in range(CELLS)),
        "empty_count": int(out["empty_count"][i]),
    }


class Game:
    """One game, played through the network. `random` is a random.Random."""

    def __init__(self, random, network=None):
        self.network = network or game.build()
        self.random = random
        self.board = rules.start(random)
        self.score = 0
        self.won = 0
        self.game_over = 0
        self.last_inputs = None  # the inputs of the last move, for last_move()

    def over(self):
        return bool(self.won or self.game_over)

    def press(self, direction):
        slot = self.random.randrange(SLOTS)
        inputs = network_inputs([self.board], [self.score], [direction], [slot])
        out = read_outputs(self.network.run(inputs))
        self.last_inputs = {name: float(values[0]) for name, values in inputs.items()}
        self.board, self.score = out["board"], out["score"]
        self.won, self.game_over = out["won"], out["game_over"]
        return out

    def last_move(self):
        """What the network computed for the last move, read from its named values. None before the first move.

        The values are exponents (0 is empty). Each line is in the order the network reads it: position 0 is at
        the edge the tiles move toward.
        """
        if self.last_inputs is None:
            return None
        values = self.network.trace(self.last_inputs)

        def exponents(name, count):
            return [int(values[f"{name}{i}"]) for i in range(count)]

        spawned = [c for c in range(CELLS) if values.get(f"spawn{c}", 0) == 1]
        return {
            "direction": next(d for d in DIRECTIONS if self.last_inputs[f"key_{d}"] == 1),
            "lines": [
                {
                    "read": exponents(f"line{line}/read", SIZE),
                    "packed": exponents(f"line{line}/packed", SIZE),
                    "merges": exponents(f"line{line}/merges", SIZE - 1),
                    "result": exponents(f"line{line}/line", SIZE),
                    "points": int(values[f"line{line}/gain"]),
                }
                for line in range(SIZE)
            ],
            "empty_count": int(values["empty_count"]),
            "slot": int(self.last_inputs["slot"]),
            "k": int(values["spawn_k"]),
            "spawned_cell": spawned[0] if spawned else None,
        }
