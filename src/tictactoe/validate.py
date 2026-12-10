"""Mathematical exhaustive verification of the compiled Tic-Tac-Toe ReLU network.

    uv run ttt-validate

Checks every single point in the entire finite input domain:
1. All reachable states (from the empty board) x all 9 moves (including illegal moves).
2. All 3^9 = 19,683 boards x 2 players x 9 moves = 354,294 total input combinations.

Exits with status 1 if any output deviates from running `rules.step` directly in Python.
"""

from collections import deque
import itertools
import sys
import time

import numpy as np

from tictactoe.rules import compile_game, step


def _check_batch(compiled, boards: list[tuple[int, ...]], players: list[int], moves: list[int]) -> int:
    """Run one batch through the compiled network and compare every output to Python `step`."""
    net_out = compiled.network.run(
        compiled.pack_batch(board=boards, player=players, move=moves)
    )
    mismatches = 0
    for i, (board, player, move) in enumerate(zip(boards, players, moves)):
        expected = step(board, player, move)
        got_board = [int(round(float(net_out[f"board{c}"][i]))) for c in range(9)]
        got_player = int(round(float(net_out["player"][i])))
        got_winner = int(round(float(net_out["winner"][i])))
        got_draw = int(round(float(net_out["draw"][i])))
        got_over = int(round(float(net_out["game_over"][i])))
        got_legal = int(round(float(net_out["legal"][i])))
        if (
            got_board != expected["board"]
            or got_player != expected["player"]
            or got_winner != expected["winner"]
            or got_draw != int(expected["draw"])
            or got_over != int(expected["game_over"])
            or got_legal != int(expected["legal"])
        ):
            mismatches += 1
            if mismatches <= 5:
                print(
                    f"MISMATCH board={board} player={player} move={move}\n"
                    f"  expected={expected}\n"
                    f"  got=board={got_board} player={got_player} winner={got_winner} "
                    f"draw={got_draw} game_over={got_over} legal={got_legal}"
                )
    return mismatches


def verify_reachable(compiled) -> tuple[int, int, int]:
    """BFS every reachable (board, player) state from the empty board and test all 9 moves on each."""
    start = ((0,) * 9, 1)
    seen = {start}
    queue = deque([start])
    while queue:
        board, player = queue.popleft()
        for move in range(9):
            res = step(board, player, move)
            if res["legal"]:
                nxt = (tuple(res["board"]), res["player"])
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)

    boards, players, moves = [], [], []
    for board, player in seen:
        for move in range(9):
            boards.append(board)
            players.append(player)
            moves.append(move)

    mismatches = _check_batch(compiled, boards, players, moves)
    return len(seen), len(boards), mismatches


def verify_full_domain(compiled, batch_size: int = 19_683) -> tuple[int, int]:
    """Exhaustively verify all 3^9 * 2 * 9 = 354,294 possible (board, player, move) inputs."""
    all_boards = list(itertools.product((0, 1, 2), repeat=9))
    total = 0
    mismatches = 0
    for player in (1, 2):
        for move in range(9):
            players = [player] * len(all_boards)
            moves = [move] * len(all_boards)
            for start in range(0, len(all_boards), batch_size):
                end = start + batch_size
                mismatches += _check_batch(
                    compiled,
                    all_boards[start:end],
                    players[start:end],
                    moves[start:end],
                )
                total += end - start if end <= len(all_boards) else len(all_boards) - start
    return total, mismatches


def main():
    t0 = time.perf_counter()
    compiled = compile_game()
    stats = compiled.network.stats()
    print(
        f"Compiled tictactoe.step: {stats['inputs']} inputs -> "
        f"{stats['neurons']} neurons ({stats['hidden_layers']} hidden layers, "
        f"{stats['copies']} copies, {stats['nonzero_parameters']} nonzero params) -> "
        f"{stats['outputs']} outputs"
    )

    t1 = time.perf_counter()
    states, reachable_pairs, reachable_bad = verify_reachable(compiled)
    t2 = time.perf_counter()
    print(
        f"Reachable states: {states:,} states x 9 moves = {reachable_pairs:,} cases, "
        f"{reachable_bad} mismatches ({t2 - t1:.2f}s)"
    )

    total_domain, domain_bad = verify_full_domain(compiled)
    t3 = time.perf_counter()
    print(
        f"Full input domain (3^9 x 2 x 9): {total_domain:,} cases, "
        f"{domain_bad} mismatches ({t3 - t2:.2f}s)"
    )
    print(f"Total time: {t3 - t0:.2f}s")

    if reachable_bad or domain_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
