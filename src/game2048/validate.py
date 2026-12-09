"""Checks that the network computes exactly the rules in rules.py.

    uv run validate

1. Every line of exponents 0..7, in all 4 directions: the board after the move and the points.
2. Every random number 0..2519, on 3 boards for each number of empty cells after the move (1 to 8): where the new
   2 goes, the score and the status bits.
3. 100,000 random states (board, score, arrow, random number): everything the network outputs.

Prints how many cases each check ran and how many differed, and exits with status 1 if any did.
"""

import itertools
import random
import sys

from game2048 import game
from game2048 import host
from game2048 import rules
from game2048.rules import CELLS, DIRECTIONS, SIZE, SLOTS


def differences(network, boards, scores, directions, slots):
    """Runs a batch through the network and through rules.step. Returns how many states differ."""
    out = network.run(host.network_inputs(boards, scores, directions, slots))
    differ = 0
    for i, state in enumerate(zip(boards, scores, directions, slots)):
        got = host.read_outputs(out, i)
        expected = rules.step(*state)
        differ += any(got[name] != expected[name] for name in expected)
    return differ


def every_line(network):
    """Each board holds 3 lines, written in the move's direction; compares the board before the new 2."""
    lines = list(itertools.product(range(rules.WIN_EXPONENT + 1), repeat=SIZE))  # all 8^3 = 512 lines
    distinct = len(lines)
    lines += lines[: -len(lines) % SIZE]  # padded to a multiple of 3, the lines per board
    cases = differ = 0
    for direction in DIRECTIONS:
        boards = []
        for first in range(0, len(lines), SIZE):
            board = [0] * CELLS
            for line in range(SIZE):
                for position in range(SIZE):
                    board[rules.line_cell(direction, line, position)] = lines[first + line][position]
            boards.append(tuple(board))
        out = network.run(host.network_inputs(boards, [0] * len(boards), [direction] * len(boards), [0] * len(boards)))
        for i, board in enumerate(boards):
            got = host.read_outputs(out, i)
            expected, gain = rules.move(board, direction)
            differ += got["after"] != expected or got["score"] != gain
        cases += distinct
    return cases, differ


def every_slot(network, rng):
    found = {n: [] for n in range(1, CELLS)}
    while any(len(boards) < 3 for boards in found.values()):
        board = tuple(rng.randrange(4) if rng.random() < 0.6 else 0 for _ in range(CELLS))
        direction = rng.choice(DIRECTIONS)
        after, _ = rules.move(board, direction)
        if after != board and len(found[after.count(0)]) < 3:
            found[after.count(0)].append((board, direction))
    cases = differ = 0
    for board, direction in itertools.chain(*found.values()):
        differ += differences(network, [board] * SLOTS, [0] * SLOTS, [direction] * SLOTS, list(range(SLOTS)))
        cases += SLOTS
    return cases, differ


def random_states(network, rng, count=100_000):
    # Exponents 0..6 (a 7 ends the game), with about half the cells empty, as in real games.
    boards = [tuple(rng.randrange(1, rules.WIN_EXPONENT) if rng.random() < 0.5 else 0 for _ in range(CELLS))
              for _ in range(count)]
    scores = [rng.randrange(5000) for _ in range(count)]
    directions = [rng.choice(DIRECTIONS) for _ in range(count)]
    slots = [rng.randrange(SLOTS) for _ in range(count)]
    return count, differences(network, boards, scores, directions, slots)


def main():
    network = game.build()
    rng = random.Random(0)
    failed = False
    for name, (cases, differ) in [
        ("every line, all 4 directions", every_line(network)),
        ("every random number, 1 to 8 empty cells", every_slot(network, rng)),
        ("random states", random_states(network, rng)),
    ]:
        print(f"{name}: {cases:,} cases, {differ} differ from rules.py")
        failed |= differ > 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
