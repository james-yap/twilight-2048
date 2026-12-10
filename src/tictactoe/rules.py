"""Tic-Tac-Toe rules written in plain Python.

`step` serves double duty:
1. Running `step(board, player, move)` directly in Python is the reference oracle.
2. Passing `step` to `reluc.compile_fn` compiles its AST directly into an exact ReLU network.

Board encoding: 9 integers in row-major order (0 = empty, 1 = X, 2 = O).
Player encoding: 1 = X, 2 = O. Move encoding: 0..8.
"""

from reluc import Array, CompiledFunction, Int, compile_fn

WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),             # diagonals
)


def step(board, player, move):
    """Apply one move on a Tic-Tac-Toe board (compiled to a ReLU network by `reluc`)."""
    # 1. Check whether the game was already over before this move.
    x_won_before = any(
        board[a] == 1 and board[b] == 1 and board[c] == 1
        for a, b, c in WIN_LINES
    )
    o_won_before = any(
        board[a] == 2 and board[b] == 2 and board[c] == 2
        for a, b, c in WIN_LINES
    )
    empty_before = sum(board[i] == 0 for i in range(9))
    was_over = x_won_before or o_won_before or empty_before == 0

    # 2. A move is legal only when the game is still active and the target cell is empty.
    legal = (not was_over) and board[move] == 0

    # 3. Apply the move, or leave the board unchanged if illegal.
    next_board = list(board)
    if legal:
        next_board[move] = player

    # 4. Evaluate winner, draw, game_over, and next player on the resulting board.
    x_wins = any(
        next_board[a] == 1 and next_board[b] == 1 and next_board[c] == 1
        for a, b, c in WIN_LINES
    )
    o_wins = any(
        next_board[a] == 2 and next_board[b] == 2 and next_board[c] == 2
        for a, b, c in WIN_LINES
    )
    winner = 1 if x_wins else (2 if o_wins else 0)
    empty_after = sum(next_board[i] == 0 for i in range(9))
    draw = winner == 0 and empty_after == 0
    game_over = winner != 0 or draw
    next_player = (3 - player) if (legal and not game_over) else player

    return {
        "board": next_board,
        "player": next_player,
        "winner": winner,
        "draw": draw,
        "game_over": game_over,
        "legal": legal,
    }


def compile_game() -> CompiledFunction:
    """Compile `step` into an exact ReLU neural network."""
    return compile_fn(
        step,
        inputs={
            "board": Array(9, 0, 2),
            "player": Int(1, 2),
            "move": Int(0, 8),
        },
    )
