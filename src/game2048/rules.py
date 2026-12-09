"""The rules of the game in plain Python. This is the reference that the network is tested against.

The game is a small version of 2048: a 3 x 3 board, only 2s appear, and the game ends when a 128 appears.

A board is a tuple of 9 numbers in reading order (row by row, from the top left). Each number is an exponent:
0 is an empty cell and e is the tile 2^e, so 1 is a 2, 2 is a 4, and 7 is the winning 128.
"""

SIZE = 3
CELLS = SIZE * SIZE
WIN_EXPONENT = 7  # the tile 2^7 = 128 wins and ends the game
DIRECTIONS = ("left", "right", "up", "down")

# A new tile goes into a random empty cell. The network can't make random numbers, so the host draws a whole number
# `slot` in 0..SLOTS-1 and both the network and these rules turn it into "the k-th empty cell", with
# k = slot * n // SLOTS for n empty cells. SLOTS is the least common multiple of 1..9, so for every possible n,
# each empty cell gets exactly SLOTS / n of the slots: every empty cell is equally likely.
SLOTS = 2520


def line_cell(direction, line, position):
    """The cell at `position` of `line`, when the tiles move in `direction`.

    Position 0 is at the edge the tiles move toward. Moving left, line 1 is row 1 read from left to right
    (cells 3, 4, 5). Moving down, line 1 is column 1 read from the bottom up (cells 7, 4, 1).
    """
    far = SIZE - 1 - position
    if direction == "left":
        return line * SIZE + position
    if direction == "right":
        return line * SIZE + far
    if direction == "up":
        return position * SIZE + line
    if direction == "down":
        return far * SIZE + line
    raise ValueError(direction)


def slide_line(line):
    """Slides one line toward position 0. Returns the new line and the points scored.

    Equal neighbours merge, front first, and each tile merges at most once per move:
    [1, 1, 1] becomes [2, 1, 0], and [2, 1, 1] becomes [2, 2, 0], not [3, 0, 0].
    """
    packed = [e for e in line if e > 0]
    result = []
    gain = 0
    slot = 0
    while slot < len(packed):
        if slot + 1 < len(packed) and packed[slot] == packed[slot + 1]:
            result.append(packed[slot] + 1)
            gain += 2 ** (packed[slot] + 1)
            slot += 2
        else:
            result.append(packed[slot])
            slot += 1
    result += [0] * (len(line) - len(result))
    return result, gain


def move(board, direction):
    """Slides every line of the board. Returns the new board and the points scored."""
    after = list(board)
    gain = 0
    for line in range(SIZE):
        cells = [line_cell(direction, line, position) for position in range(SIZE)]
        slid, line_gain = slide_line([board[cell] for cell in cells])
        for cell, exponent in zip(cells, slid):
            after[cell] = exponent
        gain += line_gain
    return tuple(after), gain


def spawn(board, slot):
    """Puts a 2 into the k-th empty cell, with k = slot * n // SLOTS. A full board is returned unchanged."""
    empty = [cell for cell in range(CELLS) if board[cell] == 0]
    if not empty:
        return tuple(board)
    cell = empty[slot * len(empty) // SLOTS]
    return tuple(1 if c == cell else e for c, e in enumerate(board))


def can_move(board):
    """A move is possible while a cell is empty or two neighbours are equal."""
    for cell in range(CELLS):
        row, column = divmod(cell, SIZE)
        if board[cell] == 0:
            return True
        if column + 1 < SIZE and board[cell + 1] == board[cell]:
            return True
        if row + 1 < SIZE and board[cell + SIZE] == board[cell]:
            return True
    return False


def step(board, score, direction, slot):
    """One key press: the move, then a new 2 if the move changed the board.

    Returns a dict with the same names as the network's outputs.
    """
    after, gain = move(board, direction)
    changed = after != tuple(board)
    next_board = spawn(after, slot) if changed else after
    return {
        "board": next_board,
        "score": score + gain,
        "changed": int(changed),
        "won": int(max(next_board) >= WIN_EXPONENT),
        "game_over": int(not can_move(next_board)),
    }


def start(random):
    """A new game: two 2s in two random distinct cells. `random` is a random.Random."""
    first, second = random.sample(range(CELLS), 2)
    return tuple(1 if cell in (first, second) else 0 for cell in range(CELLS))
