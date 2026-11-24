"""Play the game in the terminal. Every move is computed by the network.

    uv run python play.py

Arrow keys or W A S D move the tiles. X shows the values inside the network for the last move.
N starts a new game, and Q quits.
"""

import random
import sys
import termios
import tty

import host
from rules import SIZE

KEYS = {
    "\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
    "w": "up", "s": "down", "d": "right", "a": "left",
}


def draw(game):
    rows = []
    for row in range(SIZE):
        cells = [game.board[row * SIZE + column] for column in range(SIZE)]
        rows.append(" ".join(f"{2 ** e if e else '.':>5}" for e in cells))
    status = "You won." if game.won else "No moves left." if game.game_over else ""
    return "\n".join([f"Score {game.score}", "", *rows, "", status]).rstrip() + "\n"


def read_key():
    key = sys.stdin.read(1)
    if key == "\x1b":
        return key + sys.stdin.read(2)  # an arrow key: ESC [ A..D
    return key.lower()


def main():
    rng = random.Random()
    game = host.Game(rng)
    settings = termios.tcgetattr(sys.stdin)
    shown = draw(game)
    tty.setcbreak(sys.stdin)
    try:
        while True:
            sys.stdout.write("\x1b[2J\x1b[H" + shown)
            sys.stdout.write("\nArrows or WASD to move, X for the network's values, N for a new game, Q to quit.\n")
            sys.stdout.flush()
            key = read_key()
            if key == "q":
                break
            if key == "n":
                game = host.Game(rng, game.network)
            elif key == "x":
                shown = draw(game) + "\n" + game.explain() + "\n"
                continue
            elif key in KEYS and not game.over():
                game.press(KEYS[key])
            shown = draw(game)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


if __name__ == "__main__":
    main()
