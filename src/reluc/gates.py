"""Exact ReLU building blocks with automatic static interval tracking.

Every value compiled by `reluc` is a `Val(expr, lo, hi)`: a linear expression `expr`
guaranteed to take integer values in `[lo, hi]`. Knowing `[lo, hi]` lets gates pick
the tightest exact big-M bound automatically and collapse boundary comparisons into a
single ReLU neuron.
"""

from dataclasses import dataclass

from reluc.net import Builder, Expr


@dataclass(frozen=True)
class Val:
    """An integer-valued expression together with its proven static range `[lo, hi]`."""

    expr: Expr
    lo: int
    hi: int

    @staticmethod
    def const(value: int) -> "Val":
        v = int(value)
        return Val(Expr(const=v), v, v)

    @property
    def is_const(self) -> bool:
        return self.expr.is_constant() and self.lo == self.hi

    @property
    def const_value(self) -> int:
        assert self.is_const, "value is not a compile-time constant"
        return int(round(self.expr.const))

    @property
    def is_bit(self) -> bool:
        return self.lo >= 0 and self.hi <= 1

    def __add__(self, other: "Val") -> "Val":
        return Val(self.expr + other.expr, self.lo + other.lo, self.hi + other.hi)

    def __neg__(self) -> "Val":
        return Val(-self.expr, -self.hi, -self.lo)

    def __sub__(self, other: "Val") -> "Val":
        return Val(self.expr - other.expr, self.lo - other.hi, self.hi - other.lo)

    def scale(self, factor: int) -> "Val":
        c = int(factor)
        if c == 0:
            return Val.const(0)
        lo, hi = self.lo * c, self.hi * c
        return Val(self.expr * c, min(lo, hi), max(lo, hi))


def not_(bit: Val) -> Val:
    """Boolean NOT on a bit {0, 1}: `1 - bit` (0 neurons)."""
    if bit.is_const:
        return Val.const(1 - bit.const_value)
    return Val(1 - bit.expr, 0, 1)


def to_bit(b: Builder, x: Val, name: str = "bool") -> Val:
    """Python truthiness (`bool(x)`) for an integer: returns `x` if already a bit, else `x != 0`."""
    if x.is_bit:
        return x
    return not_equal(b, x, Val.const(0), name)


def and_(b: Builder, *bits: Val, name: str = "and") -> Val:
    """N-way logical AND: `relu(sum(bits) - (n - 1))` (1 neuron)."""
    live = []
    for bit in bits:
        bit = to_bit(b, bit, f"{name}/b")
        if bit.is_const:
            if bit.const_value == 0:
                return Val.const(0)
            continue
        live.append(bit)
    if not live:
        return Val.const(1)
    if len(live) == 1:
        return live[0]
    total = sum((x.expr for x in live), start=Expr())
    return Val(b.relu(total - (len(live) - 1), name), 0, 1)


def or_(b: Builder, *bits: Val, name: str = "or") -> Val:
    """N-way logical OR: `1 - relu(1 - sum(bits))` (1 neuron)."""
    live = []
    for bit in bits:
        bit = to_bit(b, bit, f"{name}/b")
        if bit.is_const:
            if bit.const_value == 1:
                return Val.const(1)
            continue
        live.append(bit)
    if not live:
        return Val.const(0)
    if len(live) == 1:
        return live[0]
    total = sum((x.expr for x in live), start=Expr())
    return Val(1 - b.relu(1 - total, f"not({name})"), 0, 1)


def at_least(b: Builder, x: Val, y: Val, name: str = "ge") -> Val:
    """Integer `x >= y`: generally `relu(d + 1) - relu(d)` (2 neurons), with 1-neuron boundary cases."""
    if x.lo >= y.hi:
        return Val.const(1)
    if x.hi < y.lo:
        return Val.const(0)
    d = x - y
    if d.hi <= 0:
        # d <= 0 always, so d >= 0 iff d == 0: relu(d + 1) is 1 at d = 0 and 0 for d <= -1.
        return Val(b.relu(d.expr + 1, name), 0, 1)
    if d.lo >= -1:
        # d >= -1 always, so d >= 0 iff d != -1: 1 - relu(-d) is 0 at d = -1 and 1 for d >= 0.
        return Val(1 - b.relu(-d.expr, f"not({name})"), 0, 1)
    return Val(b.relu(d.expr + 1, f"step+({name})") - b.relu(d.expr, f"step0({name})"), 0, 1)


def _relu_shift_name(lhs: str, shift: int) -> str:
    if shift == 0:
        return f"relu({lhs})"
    return f"relu({lhs}-{shift})" if shift > 0 else f"relu({lhs}+{-shift})"


def equal(b: Builder, x: Val, y: Val, name: str = "eq") -> Val:
    """Integer `x == y`: generally `relu(d + 1) - 2*relu(d) + relu(d - 1)` (3 neurons), 1 neuron at bounds."""
    if x.hi < y.lo or x.lo > y.hi:
        return Val.const(0)
    if x.is_const and y.is_const:
        return Val.const(int(x.const_value == y.const_value))
    d = x - y
    if d.lo >= 0:
        # d >= 0 always, so d == 0 iff relu(1 - d) == 1 (1 neuron).
        return Val(b.relu(1 - d.expr, name), 0, 1)
    if d.hi <= 0:
        # d <= 0 always, so d == 0 iff relu(1 + d) == 1 (1 neuron).
        return Val(b.relu(1 + d.expr, name), 0, 1)
    if y.is_const and "==" in name:
        lhs = name.split("==", 1)[0]
        c = y.const_value
        n_plus = _relu_shift_name(lhs, c - 1)
        n_mid = _relu_shift_name(lhs, c)
        n_minus = _relu_shift_name(lhs, c + 1)
    else:
        n_plus, n_mid, n_minus = f"hat+({name})", f"hat0({name})", f"hat-({name})"
    return Val(
        b.relu(d.expr + 1, n_plus) - 2 * b.relu(d.expr, n_mid) + b.relu(d.expr - 1, n_minus),
        0,
        1,
    )


def not_equal(b: Builder, x: Val, y: Val, name: str = "ne") -> Val:
    """Integer `x != y`: `1 - (x == y)`."""
    inner = name.replace("!=", "==", 1) if "!=" in name else f"not({name})"
    return not_(equal(b, x, y, inner))


def less_than(b: Builder, x: Val, y: Val, name: str = "lt") -> Val:
    """Integer `x < y`: `1 - (x >= y)`."""
    inner = name.replace("<", ">=", 1) if "<" in name and "<=" not in name else f"not({name})"
    return not_(at_least(b, x, y, inner))


def less_equal(b: Builder, x: Val, y: Val, name: str = "le") -> Val:
    """Integer `x <= y`: `y >= x`."""
    return at_least(b, y, x, name)


def greater_than(b: Builder, x: Val, y: Val, name: str = "gt") -> Val:
    """Integer `x > y`: `1 - (y >= x)`."""
    inner = name.replace(">", "<=", 1) if ">" in name and ">=" not in name else f"not({name})"
    return not_(at_least(b, y, x, inner))


def gate(b: Builder, bit: Val, x: Val, name: str = "gate") -> Val:
    """Conditional zeroing `bit ? x : 0` using `x`'s proven bounds `[lo, hi]` (0 or 1 neuron)."""
    bit = to_bit(b, bit, f"{name}/b")
    if bit.is_const:
        return x if bit.const_value else Val.const(0)
    if x.is_const:
        return bit.scale(x.const_value)
    if x.lo >= 0:
        # For 0 <= x <= hi: relu(x - hi * (1 - bit)).
        expr = b.relu(x.expr - x.hi * (1 - bit.expr), name)
        return Val(expr, 0, x.hi)
    # General signed range [lo, hi]: shift to [0, hi - lo], gate, then shift back by lo * bit.
    span = x.hi - x.lo
    shifted = b.relu((x.expr - x.lo) - span * (1 - bit.expr), name)
    return Val(shifted + x.lo * bit.expr, min(0, x.lo), max(0, x.hi))


def mux(b: Builder, cond: Val, then_val: Val, else_val: Val, name: str = "mux") -> Val:
    """Branch selection `cond ? then_val : else_val` (0, 1, or 2 neurons)."""
    cond = to_bit(b, cond, f"{name}/c")
    if cond.is_const:
        return then_val if cond.const_value else else_val
    if then_val.expr.key() == else_val.expr.key():
        return then_val
    lo = min(then_val.lo, else_val.lo)
    hi = max(then_val.hi, else_val.hi)
    if then_val.is_const and else_val.is_const:
        c_then, c_else = then_val.const_value, else_val.const_value
        return Val(c_else + (c_then - c_else) * cond.expr, lo, hi)
    a = gate(b, cond, then_val, f"{name}/t")
    c = gate(b, not_(cond), else_val, f"{name}/f")
    return Val(a.expr + c.expr, lo, hi)


# Structured specification of every primitive, used directly by documentation generators.
GATE_SPECS = [
    {
        "operator": "x + y, x - y, c * x",
        "category": "Linear arithmetic",
        "formula": "Weighted sum folded into downstream neurons",
        "neurons": "0",
        "notes": "No neuron created; interval bounds update statically.",
    },
    {
        "operator": "not b",
        "category": "Boolean logic",
        "formula": "1 - b",
        "neurons": "0",
        "notes": "Exact for bit b in {0, 1}.",
    },
    {
        "operator": "b1 and b2 ... and bn",
        "category": "Boolean logic",
        "formula": "relu(b1 + ... + bn - (n - 1))",
        "neurons": "1",
        "notes": "Folds constants; n-way AND takes a single neuron.",
    },
    {
        "operator": "b1 or b2 ... or bn",
        "category": "Boolean logic",
        "formula": "1 - relu(1 - (b1 + ... + bn))",
        "neurons": "1",
        "notes": "Folds constants; n-way OR (and any(...)) takes a single neuron.",
    },
    {
        "operator": "x == y",
        "category": "Comparison",
        "formula": "relu(d + 1) - 2*relu(d) + relu(d - 1), d = x - y",
        "neurons": "1 or 3",
        "notes": "Collapses to 1 neuron when d >= 0 (relu(1 - d)) or d <= 0 (relu(1 + d)).",
    },
    {
        "operator": "x != y",
        "category": "Comparison",
        "formula": "1 - (x == y)",
        "neurons": "1 or 3",
        "notes": "Reuses equal with a free linear NOT.",
    },
    {
        "operator": "x >= y, x <= y, x > y, x < y",
        "category": "Comparison",
        "formula": "relu(d + 1) - relu(d), d = x - y",
        "neurons": "1 or 2",
        "notes": "x <= y swaps operands; < and > negate >=. Collapses to 1 neuron at bounds.",
    },
    {
        "operator": "bit ? x : 0  (gate)",
        "category": "Control flow",
        "formula": "relu(x - hi * (1 - bit))  for 0 <= x <= hi",
        "neurons": "0 or 1",
        "notes": "0 neurons if x is constant (x * bit). Upper bound hi comes from interval tracking.",
    },
    {
        "operator": "if cond: a else: b  (mux)",
        "category": "Control flow",
        "formula": "gate(cond, a) + gate(1 - cond, b)",
        "neurons": "0, 1, or 2",
        "notes": "0 neurons if a, b are constants (b + (a - b) * cond) or identical; tightens bounds to [min, max].",
    },
    {
        "operator": "for i in range(N) / static seq",
        "category": "Control flow",
        "formula": "Compile-time loop unrolling",
        "neurons": "0 overhead",
        "notes": "Loop index is a compile-time constant; body is emitted N times.",
    },
    {
        "operator": "arr[idx]  (read)",
        "category": "Indexing",
        "formula": "sum_k gate(idx == k, arr[k])",
        "neurons": "0 (const idx) / O(N)",
        "notes": "Constant index is free. Dynamic index shares cached (idx == k) neurons across reads and writes.",
    },
    {
        "operator": "arr[idx] = v  (write)",
        "category": "Indexing",
        "formula": "arr[k] = mux(idx == k, v, arr[k])  for each k",
        "neurons": "0 (const idx) / O(N)",
        "notes": "Updates every slot functionally using the shared (idx == k) indicator bits.",
    },
]
