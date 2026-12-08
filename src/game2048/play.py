"""Play the game in the terminal. Every move is computed by the network.

    uv run play

Arrow keys or W A S D move the tiles. N starts a new game, and Q quits. Under the board, a panel shows what the
network computed for the last move, read from its neurons. E writes the whole network with the values of the last
move to `last_move.gexf`, a graph file that Gephi opens.
"""

import random
import sys
import termios
import tty

from game2048 import host
from game2048.rules import SIZE

KEYS = {
    "\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
    "w": "up", "s": "down", "d": "right", "a": "left",
}
EXPORT_PATH = "last_move.gexf"

# For each move: what a line of the network is, and the edge its position 0 is at.
LINES = {
    "left": ("row", "from the left"),
    "right": ("row", "from the right"),
    "up": ("column", "from the top"),
    "down": ("column", "from the bottom"),
}


def tiles(exponents, width):
    return " ".join(f"{2 ** e if e else '·':>{width}}" for e in exponents)


def board_lines(game):
    rows = [tiles(game.board[row * SIZE:(row + 1) * SIZE], 5) for row in range(SIZE)]
    status = "You won." if game.won else "No moves left." if game.game_over else ""
    return [f"Score {game.score}", "", *rows, "", *([status, ""] if status else [])]


def panel_lines(move):
    """The panel under the board: each line of the network as it was read, packed, merged and placed."""
    if move is None:
        return ["After each move, this shows what the network computed."]
    kind, edge = LINES[move["direction"]]
    lines = [
        f"Last move: {move['direction']}. Each {kind} is read {edge}.",
        f"{'':<8}  {'read':>11}  {'packed':>11}  {'merges':<6}  {'result':>11}  points",
    ]
    for i, line in enumerate(move["lines"]):
        merged = next((f"{s}+{s + 1}" for s, bit in enumerate(line["merges"]) if bit), "")
        lines.append(f"{f'{kind} {i}':<8}  {tiles(line['read'], 3)}  {tiles(line['packed'], 3)}  {merged:<6}  "
                     f"{tiles(line['result'], 3)}  {line['points']:>6}")
    lines.append("")
    if move["spawned_cell"] is None:
        lines.append("The move changed nothing, so no new 2.")
    else:
        row, column = divmod(move["spawned_cell"], SIZE)
        lines.append(f"New 2 in empty cell k = {move['k']} of {move['empty_count']} (slot {move['slot']}): "
                     f"row {row}, column {column}.")
    return lines


def draw(game):
    return "\n".join([*board_lines(game), *panel_lines(game.last_move())]) + "\n"


def read_key():
    key = sys.stdin.read(1)
    if key == "\x1b":
        return key + sys.stdin.read(2)  # an arrow key: ESC [ A..D
    return key.lower()


def main():
    rng = random.Random()
    game = host.Game(rng)
    settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin)
    exported = None
    try:
        while True:
            sys.stdout.write("\x1b[2J\x1b[H" + draw(game))
            sys.stdout.write("\nArrows or WASD to move, N for a new game, E to export the last move, Q to quit.\n")
            if exported:
                sys.stdout.write(f"Wrote {exported}, open it in Gephi.\n")
            sys.stdout.flush()
            key = read_key()
            exported = None
            if key == "q":
                break
            if key == "n":
                game = host.Game(rng, game.network)
            elif key == "e" and game.last_inputs is not None:
                game.network.write_gexf(game.network.trace(game.last_inputs), EXPORT_PATH)
                exported = EXPORT_PATH
            elif key in KEYS and not game.over():
                game.press(KEYS[key])
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


if __name__ == "__main__":
    main()
