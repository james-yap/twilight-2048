"""The rules of the game (see rules.py) as one network of ReLU neurons with hand-picked weights.

Every key press runs the same network once. Its inputs are the board, the score, the pressed arrow and one random
number; its outputs are the next board, the next score and three bits. There is no `if` and no loop in the network:
the Python `for` loops below run once, while the network is built, and each pass adds neurons.

The network has four parts:
1. Read the board in the order of the pressed arrow, so that every move becomes a move to the left.
2. Slide each line to the left: pack the tiles, merge equal neighbours, pack again. Every line uses the same
   weights.
3. Write the lines back into the board.
4. Spawn a 2 in a random empty cell (if the move changed the board), and compute the score, won and game over.
"""

from game2048.gates import and_, at_least, equal, gate, nonzero, not_, or_
from game2048.net import Builder
from game2048.rules import CELLS, DIRECTIONS, SIZE, SLOTS, WIN_EXPONENT, line_cell

# The largest exponent a value can have inside the network. Inputs are at most WIN_EXPONENT (the game ends there),
# and a merge adds 1.
TOP = WIN_EXPONENT + 1


def cell_line_position(direction, cell):
    """The inverse of line_cell: the line and position at which `direction` reads `cell`."""
    for line in range(SIZE):
        for position in range(SIZE):
            if line_cell(direction, line, position) == cell:
                return line, position
    raise ValueError(cell)


def slide_line_left(b, row, name):
    """One line slid toward position 0, as neurons. `row` holds SIZE exponents. Returns the line and its points."""
    slots = range(SIZE)

    # 1. Pack. A tile lands in the slot numbered by how many tiles are before it.
    occupied = [b.label(f"{name}/occupied{p}", nonzero(b, row[p], f"{name}/occupied{p}")) for p in slots]
    tiles_before = [sum(occupied[:p], start=0) for p in slots]
    # packed_from[s][p] = 1 when the tile at position p lands in slot s. A tile never moves right, so p >= s.
    packed_from = [
        [and_(b, occupied[p], equal(b, tiles_before[p], s, f"{name}/before{p}=={s}"), name=f"{name}/from{p}to{s}")
         if p >= s else 0
         for p in slots]
        for s in slots
    ]
    packed = [
        b.label(f"{name}/packed{s}",
                sum((gate(b, packed_from[s][p], row[p], TOP, f"{name}/move{p}to{s}") for p in slots if p >= s),
                    start=0))
        for s in slots
    ]
    filled = [nonzero(b, packed[s], f"{name}/filled{s}") for s in slots]

    # 2. Merge. Slot s merges with slot s + 1 when both hold equal tiles and slot s didn't already merge into s - 1.
    merges = []
    for s in range(SIZE - 1):
        same = equal(b, packed[s], packed[s + 1], f"{name}/same{s}")
        not_taken = [not_(merges[s - 1])] if s > 0 else []
        merges.append(b.label(f"{name}/merges{s}", and_(b, filled[s + 1], same, *not_taken, name=f"{name}/merges{s}")))
    merges.append(0)  # the last slot has no neighbour on its right

    # 3. Pack again. A surviving tile moves left by the number of merges before it.
    survives = [filled[0]] + [
        and_(b, filled[s], not_(merges[s - 1]), name=f"{name}/survives{s}") for s in range(1, SIZE)
    ]
    final_slot = [s - sum(merges[: max(0, s - 1)], start=0) for s in slots]
    lands = [
        [and_(b, survives[s], equal(b, final_slot[s], f, f"{name}/final{s}=={f}"), name=f"{name}/lands{s}at{f}")
         if f <= s else 0
         for f in slots]
        for s in slots
    ]
    line = [
        b.label(f"{name}/line{f}",
                sum((gate(b, lands[s][f], packed[s] + merges[s], TOP, f"{name}/put{s}at{f}") for s in slots if s >= f),
                    start=0))
        for f in slots
    ]

    # Points: a merge of two 2^e tiles scores 2^(e + 1).
    gain = sum(
        (2 ** (e + 1) * and_(b, merges[s], equal(b, packed[s], e, f"{name}/packed{s}=={e}"), name=f"{name}/scores{s}e{e}")
         for s in range(SIZE - 1) for e in range(1, WIN_EXPONENT + 1)),
        start=0,
    )
    return line, b.label(f"{name}/gain", gain)


def build():
    b = Builder()
    board = [b.input(f"board{c}") for c in range(CELLS)]
    score = b.input("score")
    keys = {d: b.input(f"key_{d}") for d in DIRECTIONS}  # exactly one of them is 1
    slot = b.input("slot")  # a random whole number in 0..SLOTS-1

    # 1. Read the board in the arrow's order. Only the pressed key's term is not 0.
    rows = [
        [b.label(f"line{line}/read{p}",
                 sum((gate(b, keys[d], board[line_cell(d, line, p)], TOP, f"read/{d}/line{line}/{p}")
                      for d in DIRECTIONS),
                     start=0))
         for p in range(SIZE)]
        for line in range(SIZE)
    ]

    # 2. Slide every line to the left.
    slid = [slide_line_left(b, rows[line], f"line{line}") for line in range(SIZE)]

    # 3. Write the lines back: the same sum over the 4 directions, the other way around.
    after = []
    for c in range(CELLS):
        terms = []
        for d in DIRECTIONS:
            line, p = cell_line_position(d, c)
            terms.append(gate(b, keys[d], slid[line][0][p], TOP, f"write/{d}/cell{c}"))
        after.append(b.label(f"after{c}", sum(terms, start=0)))
    unchanged = and_(b, *(equal(b, after[c], board[c], f"cell{c}_kept") for c in range(CELLS)), name="unchanged")
    changed = b.label("changed", not_(unchanged))

    # 4. Spawn a 2 in the k-th empty cell, k = slot * n // SLOTS for n empty cells. The network has no products, so
    # k is counted with thresholds: for each possible n, k is the number of thresholds m * SLOTS / n that slot
    # reaches, and only the actual n's thresholds count.
    empty = [not_(nonzero(b, after[c], f"after{c}_filled")) for c in range(CELLS)]
    empty_count = b.label("empty_count", sum(empty, start=0))
    k = 0
    for n in range(2, CELLS + 1):
        is_n = equal(b, empty_count, n, f"empty_count=={n}")
        for m in range(1, n):
            reached = at_least(b, slot, m * SLOTS // n, f"slot>={m * SLOTS // n}")
            k = k + and_(b, is_n, reached, name=f"n{n}_past{m}")
    k = b.label("spawn_k", k)
    spawned = [
        and_(b, changed, empty[c], equal(b, sum(empty[:c], start=0), k, f"cell{c}_is_kth"), name=f"spawn{c}")
        for c in range(CELLS)
    ]
    next_board = [after[c] + spawned[c] for c in range(CELLS)]

    next_score = score + sum((gain for _, gain in slid), start=0)
    won = or_(b, *(at_least(b, next_board[c], WIN_EXPONENT, f"cell{c}_won") for c in range(CELLS)), name="won")
    neighbours = [(c, c + 1) for c in range(CELLS) if c % SIZE + 1 < SIZE] + \
                 [(c, c + SIZE) for c in range(CELLS) if c + SIZE < CELLS]
    can_move = or_(
        b,
        *(not_(nonzero(b, next_board[c], f"next{c}_filled")) for c in range(CELLS)),
        *(equal(b, next_board[x], next_board[y], f"next{x}=={y}") for x, y in neighbours),
        name="can_move",
    )

    for c in range(CELLS):
        b.output(f"board{c}", next_board[c])
    b.output("score", next_score)
    b.output("changed", changed)
    b.output("won", won)
    b.output("game_over", not_(can_move))
    # The board after the move, before the new 2, and its number of empty cells. The expectiminimax agent uses
    # these to list the places a 2 can appear.
    for c in range(CELLS):
        b.output(f"after{c}", after[c])
    b.output("empty_count", empty_count)
    return b.compile()
