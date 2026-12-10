# reluc

A small compiler that turns a bounded subset of Python into an exact feedforward ReLU neural network. No weight is
learned. Every call to the compiled network runs the same fixed sequence of dense `relu(W x + b)` layers, followed by
one linear output layer, with no `if` and no loop at runtime.

The source function is ordinary Python, so the same function can be called directly as a reference oracle and compiled
via `compile_fn` to check that the network never deviates from it.

## Using it

```python
from reluc import Array, Int, compile_fn

def step(board, player, move):
    next_board = list(board)
    if board[move] == 0:
        next_board[move] = player
    return {"board": next_board}

compiled = compile_fn(
    step,
    inputs={"board": Array(9, 0, 2), "player": Int(1, 2), "move": Int(0, 8)},
)
compiled.call(board=[0] * 9, player=1, move=4)
```

## Files

In reading order:

- `net.py`: the DAG-to-layer backend. Each neuron is `relu(w . x + b)`. `Builder` folds constants and deduplicates
  identical ReLUs; `Builder.compile` schedules neurons by depth into `x = relu(W x + b)` layers plus a linear output
  layer, and exports graphs and live updates for Gephi.
- `gates.py`: the building blocks (`not_`, `and_`, `or_`, `equal`, `at_least`, `gate`, `mux`) over `Val(expr, lo, hi)`,
  each carrying a proven integer interval `[lo, hi]`.
- `frontend.py`: the Python AST walker (`compile_fn`). Unrolls static loops and comprehensions, lowers `if/elif/else`
  and dynamic indexing to `mux` and `gate`, and records which neurons each statement emitted.
- `__init__.py`: the public exports (`compile_fn`, `Int`, `Array`, `CompiledFunction`, `CompileError`, `Network`).

## How it works

Every value in the compiler is a `Val(expr, lo, hi)`: a weighted sum of earlier nodes plus a constant, paired with the
tightest integer interval `[lo, hi]` the compiler can prove statically. Inputs must have `lo >= 0`.

1. **Linear ops cost zero neurons.** Adding, subtracting, scaling by a constant, and `not b` (`1 - b`) produce a new
   `Expr` without adding any neuron. They fold straight into the weights of whichever ReLU reads them next.
2. **Logic and comparisons are exact ReLUs.** N-way `and` and `or` take 1 neuron each. Integer `x >= y` takes 2 neurons
   (`relu(d + 1) - relu(d)`) and `x == y` takes 3 (`relu(d + 1) - 2 relu(d) + relu(d - 1)`), where `d = x - y`. When
   the interval `[lo, hi]` proves `d` sits on one side of 0 (such as `x == 0` when `x >= 0`), both collapse to 1 neuron.
3. **Control flow becomes data flow.** Static `for` loops and comprehensions (`sum`, `any`, `all`) unroll at compile
   time. An `if / else` compiles both branches and merges every changed variable with `mux(cond, a, b)`, using the
   interval bounds `[lo, hi]` to pick exact big-M weights automatically. Dynamic indexing `arr[idx]` reads or updates
   all slots via cached `idx == k` indicator bits.
4. **Depth scheduling into dense layers.** `Network` places every neuron at `1 + max(input depths)`. Any node still
   needed by a later layer is carried forward by an identity copy neuron `relu(1 * x) = x`, which is exact because
   inputs are non-negative and every hidden neuron is a ReLU.
