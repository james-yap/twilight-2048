"""The building blocks: logic and comparisons as ReLU neurons with hand-picked weights.

A bit is a value that is exactly 0 or 1. Whole numbers are values in 0, 1, 2, ... (or their differences).
Each function adds its neurons to the Builder `b` and returns an Expr.
"""


def not_(bit):
    """1 - bit. No neuron: a weighted sum folds into whatever reads it."""
    return 1 - bit


def and_(b, *bits, name="and"):
    """All bits are 1: relu(sum - (n - 1)) is 1 only when every bit is 1."""
    return b.relu(sum(bits) - (len(bits) - 1), name)


def or_(b, *bits, name="or"):
    """Some bit is 1: 1 - relu(1 - sum)."""
    return 1 - b.relu(1 - sum(bits), name)


def at_least(b, x, c, name="at_least"):
    """The bit x >= c, for whole numbers x and c: relu(x - c + 1) - relu(x - c)."""
    return b.relu(x - c + 1, f"{name}+1") - b.relu(x - c, name)


def equal(b, x, y, name="equal"):
    """The bit x == y, for whole numbers: a "hat" of d = x - y.

    relu(d + 1) - 2 relu(d) + relu(d - 1) is 1 at d = 0 and 0 at every other whole number d.
    """
    d = x - y
    return b.relu(d + 1, f"{name}+1") - 2 * b.relu(d, name) + b.relu(d - 1, f"{name}-1")


def gate(b, bit, x, top, name="gate"):
    """bit ? x : 0, for 0 <= x <= top: relu(x - top * (1 - bit)).

    When bit is 1, this is relu(x) = x. When bit is 0, x - top <= 0, so the ReLU gives 0.
    """
    return b.relu(x - top * (1 - bit), name)


def nonzero(b, x, name="nonzero"):
    """The bit x >= 1, for a whole number x >= 0: x - relu(x - 1). One neuron, named `name` + "-1"."""
    return x - b.relu(x - 1, f"{name}-1")
