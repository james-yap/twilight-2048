"""Prints the numbers used in the report: the network's size, and games played by both agents.

    uv run measure [games]

Every move of every game is also checked against the plain rules (rules.py).
"""

import collections
import random
import statistics
import sys
import time

from game2048 import agents
from game2048 import game
from game2048 import host
from game2048 import rules

PARTS = [
    ("1. read lines in the arrow's order", lambda n: n.startswith("read/")),
    ("2. slide lines", lambda n: n.startswith("line")),
    ("3. write lines back", lambda n: n.startswith(("write/", "unchanged")) or n.endswith("_kept") or "_kept" in n),
    ("4. spawn a 2", lambda n: n.startswith(("after", "empty_count", "slot>=", "spawn")) or "_past" in n or "_is_kth" in n),
    ("5. won and game over", lambda n: n.startswith(("next", "won", "can_move")) or "_won" in n),
]


def network_size(network):
    neurons = [n for n in network.nodes if n.expr is not None]
    print(f"inputs {len(network.input_names)}, outputs {len(network.output_names)}")
    print(f"neurons {len(neurons)}, layers {len(network.weights)} + 1 linear output layer")
    copies = sum(s["copies"] for s in network.summary())
    print(f"copies (relu(x) = x, carrying a value to a later layer) {copies}")
    weights = sum(W.size + b.size for W, b in zip(network.weights, network.biases))
    weights += network.output_weights.size + network.output_biases.size
    nonzero = sum(int((W != 0).sum()) + int((b != 0).sum()) for W, b in zip(network.weights, network.biases))
    nonzero += int((network.output_weights != 0).sum()) + int((network.output_biases != 0).sum())
    print(f"parameters (weights and biases) {weights}, of which nonzero {nonzero}")
    print("layer: neurons + copies =", ", ".join(f"{s['layer']}: {s['neurons']}+{s['copies']}"
                                                for s in network.summary()))
    counted = 0
    for name, belongs in PARTS:
        part = [n for n in neurons if belongs(n.name)]
        counted += len(part)
        print(f"{name}: {len(part)} neurons, layers {min(n.depth for n in part)}-{max(n.depth for n in part)}")
    assert counted == len(neurons), "every neuron belongs to exactly one part"
    one_line = [n for n in neurons if n.name.startswith("line0/")]
    print(f"one line's slide: {len(one_line)} neurons, layers {min(n.depth for n in one_line)}-"
          f"{max(n.depth for n in one_line)}")


def play_games(network, name, make_agent, games):
    results, mismatches, moves_checked = [], 0, 0
    start = time.time()
    states_per_move = []
    for seed in range(games):
        rng = random.Random(seed)
        agent = make_agent()
        g = host.Game(rng, network)
        moves = 0
        while not g.over():
            before = (g.board, g.score)
            evaluated = getattr(agent, "states_evaluated", 0)
            direction = agent(agents.State(g.board, g.score), rng)
            states_per_move.append(getattr(agent, "states_evaluated", 0) - evaluated)
            out = g.press(direction)
            expected = rules.step(*before, direction, int(g.last_inputs["slot"]))
            if any(out[key] != expected[key] for key in expected):
                mismatches += 1
            moves += 1
            moves_checked += 1
        results.append((g.won, g.score, max(g.board), moves))
    seconds = time.time() - start
    wins = sum(r[0] for r in results)
    scores = [r[1] for r in results]
    tiles = collections.Counter(2 ** r[2] for r in results)
    print(f"{name}: {games} games, {wins} won ({100 * wins / games:.1f}%), "
          f"moves {moves_checked} (mismatches with rules.py: {mismatches}), {seconds:.1f} s")
    print(f"  score median {statistics.median(scores)}, mean {statistics.mean(scores):.1f}, "
          f"min {min(scores)}, max {max(scores)}")
    print(f"  moves per game mean {statistics.mean(r[3] for r in results):.1f}")
    print(f"  largest tile: {dict(sorted(tiles.items()))}")
    if any(states_per_move):
        print(f"  states the network computed per move: mean {statistics.mean(states_per_move):.0f}, "
              f"max {max(states_per_move)}")


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    network = game.build()
    network_size(network)
    play_games(network, "random agent", lambda: agents.random_agent, games)
    play_games(network, "expectiminimax (2 moves)", lambda: agents.Expectiminimax(network), games)


if __name__ == "__main__":
    main()
