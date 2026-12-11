"""Measurements for the compiled Tic-Tac-Toe network and its players.

    uv run ttt-measure

Prints network size, per-stage neuron counts, exhaustive validation timings, and 1,000
seeded games for each of the four matchups between `RandomAgent` and `MinimaxAgent`.
"""

import random
import statistics
import time

from tictactoe.agents import MinimaxAgent, RandomAgent
from tictactoe.rules import compile_game, step


def play_matchup(compiled, make_x, make_o, games: int = 1000) -> dict:
    """Play `games` seeded games, verifying every transition against `rules.step`."""
    x_wins = 0
    o_wins = 0
    draws = 0
    moves_per_game: list[int] = []
    mismatches = 0

    t0 = time.perf_counter()
    # Reuse MinimaxAgent caches across games while re-seeding tie-breaking per game.
    agent_x = make_x(compiled, random.Random(0))
    agent_o = make_o(compiled, random.Random(0))

    for seed in range(games):
        agent_x.rng = random.Random(seed * 2)
        agent_o.rng = random.Random(seed * 2 + 1)
        board = [0] * 9
        player = 1
        moves = 0
        while True:
            agent = agent_x if player == 1 else agent_o
            move = agent.choose_move(board, player)
            got = compiled.call(board=board, player=player, move=move)
            expected = step(board, player, move)
            if (
                got["board"] != expected["board"]
                or got["player"] != expected["player"]
                or got["winner"] != expected["winner"]
                or got["draw"] != int(expected["draw"])
                or got["game_over"] != int(expected["game_over"])
                or got["legal"] != int(expected["legal"])
            ):
                mismatches += 1
            board = got["board"]
            player = got["player"]
            moves += 1
            if got["game_over"]:
                if got["winner"] == 1:
                    x_wins += 1
                elif got["winner"] == 2:
                    o_wins += 1
                else:
                    draws += 1
                moves_per_game.append(moves)
                break

    elapsed = time.perf_counter() - t0
    return {
        "games": games,
        "x_wins": x_wins,
        "o_wins": o_wins,
        "draws": draws,
        "total_moves": sum(moves_per_game),
        "mean_moves": statistics.mean(moves_per_game),
        "min_moves": min(moves_per_game),
        "max_moves": max(moves_per_game),
        "mismatches": mismatches,
        "seconds": elapsed,
    }


def main():
    compiled = compile_game()
    stats = compiled.network.stats()
    sparsity = 100.0 * (1.0 - stats["nonzero_parameters"] / stats["parameters"])

    print(f"inputs {stats['inputs']}, outputs {stats['outputs']}")
    print(f"neurons {stats['neurons']}, hidden layers {stats['hidden_layers']} + 1 linear output layer")
    print(f"copies (relu(x) = x) {stats['copies']}")
    print(
        f"parameters {stats['parameters']}, nonzero {stats['nonzero_parameters']} "
        f"({sparsity:.1f}% zero)"
    )
    layers_str = ", ".join(f"{l['layer']}: {l['neurons']}+{l['copies']}" for l in stats["layers"])
    print(f"layer (fresh+copies): {layers_str}")

    # Group statement records into the four logical stages of rules.step.
    stages = [
        ("1. check whether game was already over", (4, 13)),
        ("2. check legality (board[move] == 0)", (16, 16)),
        ("3. apply move (if legal: next_board[move] = player)", (19, 21)),
        ("4. check win, draw, game over, and next player", (24, 36)),
    ]
    for label, (lo, hi) in stages:
        st_neurons = [n for s in compiled.statements if lo <= s.lineno <= hi for n in s.neurons]
        depths = [
            d
            for s in compiled.statements
            if lo <= s.lineno <= hi and s.depth_min is not None
            for d in (s.depth_min, s.depth_max)
        ]
        print(f"  {label}: {len(st_neurons)} neurons, layers {min(depths)}-{max(depths)}")

    # Benchmark all four player matchups (1,000 games each).
    matchups = [
        ("Random (X) vs Random (O)", RandomAgent, RandomAgent),
        ("Random (X) vs Minimax (O)", RandomAgent, MinimaxAgent),
        ("Minimax (X) vs Random (O)", MinimaxAgent, RandomAgent),
        ("Minimax (X) vs Minimax (O)", MinimaxAgent, MinimaxAgent),
    ]
    print("\nMatchups (1,000 games each):")
    for title, make_x, make_o in matchups:
        r = play_matchup(compiled, make_x, make_o, games=1000)
        print(
            f"  {title}: X won {r['x_wins']} ({r['x_wins']/10:.1f}%), "
            f"O won {r['o_wins']} ({r['o_wins']/10:.1f}%), "
            f"draws {r['draws']} ({r['draws']/10:.1f}%) | "
            f"moves mean {r['mean_moves']:.2f} (min {r['min_moves']}, max {r['max_moves']}, "
            f"total {r['total_moves']}) | mismatches {r['mismatches']} | {r['seconds']:.2f}s"
        )


if __name__ == "__main__":
    main()
