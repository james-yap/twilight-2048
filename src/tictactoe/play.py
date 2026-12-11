"""Play Tic-Tac-Toe in the terminal against a Minimax opponent.

    uv run ttt-play [--gephi]

Every move — both yours (X) and the computer's (O) — is computed exclusively by the
compiled ReLU neural network. Press 0-8 to place X, N for a new game, Q to quit.

With --gephi, startup writes `tictactoe.gexf` and attempts to clear any open Gephi
workspace to 0. Every move (starting with move 1) streams updated `value` and `active`
attributes to http://localhost:8080/tictactoe?operation=updateGraph, and N clears it again.
"""

import argparse
import json
import sys
import termios
import time
import tty
import urllib.request

from tictactoe.agents import MinimaxAgent
from tictactoe.rules import compile_game

MARKS = {0: "·", 1: "X", 2: "O"}
GEXF_PATH = "tictactoe.gexf"
GEPHI_URL = "http://localhost:8080/tictactoe?operation=updateGraph"


def render_board(board: list[int]) -> list[str]:
    """Render the 3x3 board beside a 0-8 key map."""
    lines = []
    for r in range(3):
        cells = "  ".join(MARKS[board[r * 3 + c]] for c in range(3))
        keys = "  ".join(str(r * 3 + c) for c in range(3))
        lines.append(f"  {cells}        {keys}")
    return lines


def render_screen(
    board: list[int],
    player: int,
    winner: int,
    draw: int,
    game_over: int,
    last_info: str,
    gephi_status: str | None,
) -> str:
    lines = ["Tic-Tac-Toe (You = X, Computer = O)", ""]
    lines.extend(render_board(board))
    lines.append("")
    if winner == 1:
        lines.append("Result: You win.")
    elif winner == 2:
        lines.append("Result: Computer wins.")
    elif draw:
        lines.append("Result: Draw.")
    else:
        turn = "Your turn (X)" if player == 1 else "Computer thinking (O)…"
        lines.append(turn)
    if last_info:
        lines.append(last_info)
    lines.append("")
    lines.append("Keys 0-8 to move, N for a new game, Q to quit.")
    if gephi_status:
        lines.append(gephi_status)
    return "\n".join(lines) + "\n"


def _send_gephi(payload: dict) -> tuple[bool, str | None]:
    body = json.dumps(payload).encode()
    try:
        # Read the full reply: Gephi echoes each event back and stops if the pipe closes early.
        with urllib.request.urlopen(
            urllib.request.Request(GEPHI_URL, data=body, method="POST"), timeout=2
        ) as reply:
            reply.read()
    except OSError as error:
        return False, str(error)
    return True, None


def init_gephi(compiled) -> str:
    """Write `tictactoe.gexf` on boot and attempt to wipe any already-open Gephi workspace."""
    compiled.network.write_gexf(None, GEXF_PATH)
    ok, _ = _send_gephi(compiled.network.gephi_clear())
    if ok:
        return "Cleared activations in Gephi."
    return (
        f"Wrote {GEXF_PATH}: open it (or a saved .gephi project) in Gephi and start "
        f"the Graph Streaming Master Server."
    )


def push_to_gephi(compiled, flat_inputs: dict[str, float]) -> str:
    """Stream updated node values to Gephi."""
    ok, error = _send_gephi(compiled.network.gephi_update(flat_inputs))
    if not ok:
        return f"Gephi update failed ({error}). Is the Master Server running at {GEPHI_URL}?"
    return "Streamed activations to Gephi."


def clear_gephi(compiled) -> str:
    """Reset every node in Gephi to value=0, active=0 on a new game."""
    ok, error = _send_gephi(compiled.network.gephi_clear())
    if not ok:
        return f"Gephi clear failed ({error}). Is the Master Server running at {GEPHI_URL}?"
    return "Cleared activations in Gephi."


def summarize_move(compiled, actor: str, move: int, flat_inputs: dict[str, float], result: dict) -> str:
    trace = compiled.network.trace(flat_inputs)
    active_neurons = sum(1 for n in compiled.network.nodes if n.expr is not None and trace[n.name] != 0)
    total_neurons = sum(1 for n in compiled.network.nodes if n.expr is not None)
    row, col = divmod(move, 3)
    if not result["legal"]:
        return f"Network rejected {actor} move {move} (row {row}, col {col}): square occupied."
    return (
        f"Last move: {actor} -> square {move} (row {row}, col {col}) | "
        f"{active_neurons}/{total_neurons} neurons active"
    )


def main():
    parser = argparse.ArgumentParser(description="Play Tic-Tac-Toe against a compiled-network Minimax agent.")
    parser.add_argument(
        "--gephi",
        action="store_true",
        help=f"write {GEXF_PATH} on the first move and stream live neuron activations to Gephi",
    )
    args = parser.parse_args()

    compiled = compile_game()
    opponent = MinimaxAgent(compiled)

    def new_state():
        return [0] * 9, 1, 0, 0, 0, ""

    board, player, winner, draw, game_over, last_info = new_state()
    gephi_status: str | None = init_gephi(compiled) if args.gephi else None

    def redraw():
        sys.stdout.write(
            "\x1b[2J\x1b[H"
            + render_screen(board, player, winner, draw, game_over, last_info, gephi_status)
        )
        sys.stdout.flush()

    settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin)
    try:
        while True:
            redraw()
            key = sys.stdin.read(1).lower()
            if key == "q":
                break
            if key == "n":
                board, player, winner, draw, game_over, last_info = new_state()
                if args.gephi:
                    gephi_status = clear_gephi(compiled)
                continue
            if key in "012345678" and not game_over and player == 1:
                move = int(key)
                flat = compiled.pack_one(board=board, player=player, move=move)
                res = compiled.call(board=board, player=player, move=move)
                last_info = summarize_move(compiled, "X", move, flat, res)
                board = res["board"]
                player = res["player"]
                winner = res["winner"]
                draw = res["draw"]
                game_over = res["game_over"]
                if args.gephi:
                    gephi_status = push_to_gephi(compiled, flat)

                # If human made a legal move and the game continues, let Computer (O) reply.
                if res["legal"] and not game_over:
                    redraw()
                    if args.gephi:
                        time.sleep(0.35)
                    ai_move = opponent.choose_move(board, player)
                    flat_ai = compiled.pack_one(board=board, player=player, move=ai_move)
                    res_ai = compiled.call(board=board, player=player, move=ai_move)
                    last_info = summarize_move(compiled, "O", ai_move, flat_ai, res_ai)
                    board = res_ai["board"]
                    player = res_ai["player"]
                    winner = res_ai["winner"]
                    draw = res_ai["draw"]
                    game_over = res_ai["game_over"]
                    if args.gephi:
                        gephi_status = push_to_gephi(compiled, flat_ai)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


if __name__ == "__main__":
    main()
