"""Python AST frontend that compiles a bounded Python subset to an exact ReLU network.

The input is an ordinary Python function. Running the function directly in Python serves
as the reference oracle; passing the same function to `compile_fn` walks its AST and lowers
every operation into exact ReLU gates via `reluc.gates` and `reluc.net`.
"""

import ast
from dataclasses import dataclass
import inspect
import textwrap
from typing import Any, Callable

import numpy as np

from reluc.gates import (
    Val,
    and_,
    at_least,
    equal,
    gate,
    greater_than,
    less_equal,
    less_than,
    mux,
    not_,
    not_equal,
    or_,
    to_bit,
)
from reluc.net import Builder, Expr, Network


class CompileError(Exception):
    """Raised when the source function uses a Python construct outside the reluc subset."""


@dataclass(frozen=True)
class Int:
    """Scalar integer input guaranteed to lie in `[lo, hi]` (with `lo >= 0`)."""

    lo: int
    hi: int

    def __post_init__(self):
        if self.lo < 0:
            raise ValueError("network inputs must have lo >= 0")
        if self.hi < self.lo:
            raise ValueError("hi must be >= lo")


@dataclass(frozen=True)
class Array:
    """Fixed-length integer list input of `length` cells, each in `[lo, hi]` (with `lo >= 0`)."""

    length: int
    lo: int
    hi: int

    def __post_init__(self):
        if self.length <= 0:
            raise ValueError("array length must be positive")
        if self.lo < 0:
            raise ValueError("network inputs must have lo >= 0")
        if self.hi < self.lo:
            raise ValueError("hi must be >= lo")


@dataclass(frozen=True)
class OutputSpec:
    """Proven static type and range of one compiled return field."""

    name: str
    length: int | None  # None for scalar, int for fixed-length list
    lo: int
    hi: int


@dataclass
class StatementRecord:
    """Compiler provenance for one top-level statement in the source function."""

    lineno: int
    end_lineno: int
    ast_kind: str
    code: str
    neurons: list[str]
    depth_min: int | None
    depth_max: int | None


@dataclass
class CompiledFunction:
    """Result of compiling a Python function with `compile_fn`."""

    name: str
    fn: Callable
    source: str
    tree: ast.FunctionDef
    input_schema: dict[str, Int | Array]
    output_schema: dict[str, OutputSpec]
    network: Network
    statements: list[StatementRecord]

    def pack_one(self, **kwargs) -> dict[str, float]:
        """Flatten one Python call's arguments into scalar network inputs."""
        flat: dict[str, float] = {}
        for name, spec in self.input_schema.items():
            value = kwargs[name]
            if isinstance(spec, Int):
                flat[name] = float(value)
            else:
                if len(value) != spec.length:
                    raise ValueError(f"{name}: expected length {spec.length}, got {len(value)}")
                for i, v in enumerate(value):
                    flat[f"{name}{i}"] = float(v)
        return flat

    def pack_batch(self, **kwargs) -> dict[str, np.ndarray]:
        """Flatten batched arguments into `{input_name: ndarray(batch,)}`."""
        flat: dict[str, np.ndarray] = {}
        for name, spec in self.input_schema.items():
            arr = np.asarray(kwargs[name], dtype=np.float32)
            if isinstance(spec, Int):
                flat[name] = arr
            else:
                for i in range(spec.length):
                    flat[f"{name}{i}"] = arr[:, i]
        return flat

    def unpack_one(self, net_out: dict[str, np.ndarray]) -> dict[str, Any]:
        """Unpack a batch-of-1 network output dict into plain Python ints and lists."""
        result: dict[str, Any] = {}
        for name, spec in self.output_schema.items():
            if spec.length is None:
                result[name] = int(round(float(net_out[name][0])))
            else:
                result[name] = [int(round(float(net_out[f"{name}{i}"][0]))) for i in range(spec.length)]
        return result

    def call(self, **kwargs) -> dict[str, Any]:
        """Run one example through the compiled ReLU network and return the unpacked dict."""
        packed = {k: np.array([v], dtype=np.float32) for k, v in self.pack_one(**kwargs).items()}
        return self.unpack_one(self.network.run(packed))


# Supported Python syntax summary, kept right next to the compiler so docs stay accurate.
LANGUAGE_SUBSET = [
    ("Inputs", "Int(lo, hi), Array(n, lo, hi)", "Each scalar becomes one input neuron; an array becomes n input neurons."),
    ("Literals & names", "int, bool, tuple, list, module constants", "Folded as zero-neuron constants with exact interval [c, c]."),
    ("Arithmetic", "+, -, unary -, * const", "Pure linear combinations of expressions; 0 neurons created."),
    ("Comparisons", "==, !=, <, <=, >, >=, chained", "Exact integer threshold/hat ReLUs (1 to 3 neurons); chained ops join with AND."),
    ("Boolean ops", "and, or, not", "N-way AND/OR use 1 neuron each; NOT is linear (1 - b, 0 neurons)."),
    ("Conditionals", "if / elif / else, a if c else b", "Both branches compile; mutated variables merge via mux(cond, then, else)."),
    ("Loops", "for x in range(...) / static tuple", "Unrolled at compile time with constant loop variables (0 control overhead)."),
    ("Comprehensions & builtins", "[... for ...], sum(...), any(...), all(...), len(...), list(...)", "Statically unrolled; sum is 0 neurons, any/all compile to 1 N-way OR/AND neuron."),
    ("Indexing", "arr[i], arr[i] = v, arr[:]", "Constant index is free (0 neurons). Dynamic index muxes over all slots using cached (i == k) bits."),
    ("Return", "return {name: expr, ...}", "Emits named linear outputs; lists expand to name0..name{n-1}."),
]


def _copy_env(env: dict[str, Any]) -> dict[str, Any]:
    copied = {}
    for k, v in env.items():
        copied[k] = list(v) if isinstance(v, list) else v
    return copied


def _lift_const(value: Any, node: ast.AST) -> Any:
    """Convert a Python compile-time constant (int, bool, tuple/list of them) into Val(s)."""
    if isinstance(value, bool):
        return Val.const(int(value))
    if isinstance(value, int):
        return Val.const(value)
    if isinstance(value, tuple):
        return tuple(_lift_const(x, node) for x in value)
    if isinstance(value, list):
        return [_lift_const(x, node) for x in value]
    raise CompileError(f"Line {getattr(node, 'lineno', '?')}: unsupported constant type {type(value).__name__}")


def _substitute_consts(node: ast.AST, env: dict[str, Any]) -> ast.AST:
    """Replace compile-time constant variable names (e.g. unrolled loop indices) with their literal values."""

    class _Subst(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name):
            val = env.get(n.id)
            if isinstance(val, Val) and val.is_const:
                return ast.Constant(value=val.const_value)
            return n

    return _Subst().visit(ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval").body))


def _short_label(node: ast.AST, env: dict[str, Any] | None = None, max_len: int = 32) -> str:
    rendered = _substitute_consts(node, env) if env else node
    text = ast.unparse(rendered).replace(" ", "")
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


class _Compiler:
    def __init__(self, fn: Callable, inputs: dict[str, Int | Array], globals_map: dict[str, Any]):
        self.fn = fn
        self.inputs = inputs
        self.globals_map = globals_map
        self.b = Builder()
        self.output_schema: dict[str, OutputSpec] = {}
        self.statements: list[StatementRecord] = []
        self.returned = False

    def compile(self) -> CompiledFunction:
        source = textwrap.dedent(inspect.getsource(self.fn))
        module = ast.parse(source)
        if not module.body or not isinstance(module.body[0], ast.FunctionDef):
            raise CompileError("compile_fn expects a top-level `def` function")
        fn_def = module.body[0]

        arg_names = [arg.arg for arg in fn_def.args.args]
        if set(arg_names) != set(self.inputs):
            raise CompileError(
                f"input schema keys {sorted(self.inputs)} must match function parameters {sorted(arg_names)}"
            )

        env: dict[str, Any] = {}
        for name in arg_names:
            spec = self.inputs[name]
            if isinstance(spec, Int):
                env[name] = Val(self.b.input(name), spec.lo, spec.hi)
            else:
                env[name] = [Val(self.b.input(f"{name}{i}"), spec.lo, spec.hi) for i in range(spec.length)]

        source_lines = source.splitlines()
        for stmt in fn_def.body:
            if self.returned:
                raise CompileError(f"Line {stmt.lineno}: unreachable statement after return")
            before = len(self.b.nodes)
            tag = f"L{stmt.lineno}"
            with self.b.origin(tag):
                self._exec_stmt(stmt, env)
            created = self.b.nodes[before:]
            depths = [n.depth for n in created]
            code = "\n".join(source_lines[stmt.lineno - 1 : (stmt.end_lineno or stmt.lineno)])
            self.statements.append(
                StatementRecord(
                    lineno=stmt.lineno,
                    end_lineno=stmt.end_lineno or stmt.lineno,
                    ast_kind=type(stmt).__name__,
                    code=code,
                    neurons=[n.name for n in created],
                    depth_min=min(depths) if depths else None,
                    depth_max=max(depths) if depths else None,
                )
            )

        if not self.returned:
            raise CompileError(f"Function `{fn_def.name}` must end with a return statement")

        return CompiledFunction(
            name=fn_def.name,
            fn=self.fn,
            source=source,
            tree=fn_def,
            input_schema=dict(self.inputs),
            output_schema=self.output_schema,
            network=self.b.compile(),
            statements=self.statements,
        )

    # --- Statements --------------------------------------------------------------------------

    def _exec_block(self, stmts: list[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise CompileError(f"Line {stmt.lineno}: chained assignment is not supported")
            target = stmt.targets[0]
            hint = target.id if isinstance(target, ast.Name) else None
            value = self._eval_expr(stmt.value, env, hint=hint)
            self._assign_target(target, value, env)
            if isinstance(target, ast.Name) and isinstance(value, Val):
                self.b.label(target.id, value.expr)

        elif isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise CompileError(f"Line {stmt.lineno}: augmented assignment only supports variables")
            cur = self._eval_expr(ast.Name(id=stmt.target.id, ctx=ast.Load()), env)
            rhs = self._eval_expr(stmt.value, env)
            env[stmt.target.id] = self._apply_binop(stmt.op, cur, rhs, stmt)

        elif isinstance(stmt, ast.If):
            cond_label = _short_label(stmt.test, env)
            cond = to_bit(self.b, self._eval_val(stmt.test, env, hint=cond_label), cond_label)
            if cond.is_const:
                branch = stmt.body if cond.const_value else stmt.orelse
                self._exec_block(branch, env)
                return

            then_env = _copy_env(env)
            else_env = _copy_env(env)
            self._exec_block(stmt.body, then_env)
            self._exec_block(stmt.orelse, else_env)

            for name in list(then_env):
                if name not in else_env:
                    continue
                t_val, e_val = then_env[name], else_env[name]
                if isinstance(t_val, Val) and isinstance(e_val, Val):
                    env[name] = mux(self.b, cond, t_val, e_val, name=f"if/{name}")
                elif isinstance(t_val, list) and isinstance(e_val, list):
                    if len(t_val) != len(e_val):
                        raise CompileError(f"Line {stmt.lineno}: list `{name}` changed length across branches")
                    env[name] = [
                        mux(self.b, cond, tv, ev, name=f"if/{name}{i}")
                        for i, (tv, ev) in enumerate(zip(t_val, e_val))
                    ]
                else:
                    raise CompileError(f"Line {stmt.lineno}: variable `{name}` has mismatched types across branches")

        elif isinstance(stmt, ast.For):
            seq = self._eval_static_iter(stmt.iter, env)
            for item in seq:
                self._bind_loop_target(stmt.target, item, env)
                self._exec_block(stmt.body, env)

        elif isinstance(stmt, ast.Return):
            if stmt.value is None or not isinstance(stmt.value, ast.Dict):
                raise CompileError(f"Line {stmt.lineno}: return must be a dict literal `{{name: expr, ...}}`")
            for k_node, v_node in zip(stmt.value.keys, stmt.value.values):
                if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
                    raise CompileError(f"Line {stmt.lineno}: return dict keys must be string literals")
                out_name = k_node.value
                val = self._eval_expr(v_node, env, hint=out_name)
                if isinstance(val, Val):
                    self.b.output(out_name, val.expr)
                    self.output_schema[out_name] = OutputSpec(out_name, None, val.lo, val.hi)
                elif isinstance(val, (list, tuple)) and all(isinstance(x, Val) for x in val):
                    for i, elem in enumerate(val):
                        self.b.output(f"{out_name}{i}", elem.expr)
                    self.output_schema[out_name] = OutputSpec(
                        out_name,
                        len(val),
                        min(x.lo for x in val),
                        max(x.hi for x in val),
                    )
                else:
                    raise CompileError(f"Line {stmt.lineno}: unsupported return value for `{out_name}`")
            self.returned = True

        elif isinstance(stmt, ast.Pass):
            return

        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return  # docstring

        else:
            raise CompileError(f"Line {stmt.lineno}: unsupported statement `{type(stmt).__name__}`")

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(value) != len(target.elts):
                raise CompileError(f"Line {target.lineno}: tuple unpacking length mismatch")
            for t, v in zip(target.elts, value):
                self._assign_target(t, v, env)
        elif isinstance(target, ast.Subscript):
            if not isinstance(target.value, ast.Name):
                raise CompileError(f"Line {target.lineno}: subscript assignment only supports list variables")
            arr_name = target.value.id
            arr = env.get(arr_name)
            if not isinstance(arr, list):
                raise CompileError(f"Line {target.lineno}: `{arr_name}` is not a mutable list")
            if not isinstance(value, Val):
                raise CompileError(f"Line {target.lineno}: list element must be an integer expression")
            idx = self._eval_val(target.slice, env)
            new_arr = list(arr)
            if idx.is_const:
                k = idx.const_value
                if not (0 <= k < len(arr)):
                    raise CompileError(f"Line {target.lineno}: index {k} out of range for `{arr_name}`")
                new_arr[k] = value
            else:
                if idx.lo < 0 or idx.hi >= len(arr):
                    raise CompileError(
                        f"Line {target.lineno}: dynamic index range [{idx.lo}, {idx.hi}] "
                        f"may exceed `{arr_name}` (length {len(arr)})"
                    )
                idx_label = _short_label(target.slice, env)
                for k in range(len(arr)):
                    is_k = equal(self.b, idx, Val.const(k), name=f"{idx_label}=={k}")
                    new_arr[k] = mux(self.b, is_k, value, arr[k], name=f"{arr_name}[{k}]")
            env[arr_name] = new_arr
        else:
            raise CompileError(f"Line {target.lineno}: unsupported assignment target `{type(target).__name__}`")

    def _bind_loop_target(self, target: ast.AST, item: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = item
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(item, (tuple, list)) or len(item) != len(target.elts):
                raise CompileError(f"Line {target.lineno}: loop unpacking mismatch")
            for t, v in zip(target.elts, item):
                self._bind_loop_target(t, v, env)
        else:
            raise CompileError(f"Line {target.lineno}: unsupported loop target `{type(target).__name__}`")

    def _eval_static_iter(self, node: ast.AST, env: dict[str, Any]) -> list[Any]:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            args = [self._eval_const_int(a, env) for a in node.args]
            return [Val.const(i) for i in range(*args)]
        seq = self._eval_expr(node, env)
        if isinstance(seq, (tuple, list)):
            return list(seq)
        raise CompileError(f"Line {node.lineno}: `for` iterable must be range(...) or a static tuple/list")

    # --- Expressions -------------------------------------------------------------------------

    def _eval_const_int(self, node: ast.AST, env: dict[str, Any]) -> int:
        val = self._eval_val(node, env)
        if not val.is_const:
            raise CompileError(f"Line {node.lineno}: expected a compile-time constant integer")
        return val.const_value

    def _eval_val(self, node: ast.AST, env: dict[str, Any], hint: str | None = None) -> Val:
        v = self._eval_expr(node, env, hint=hint)
        if not isinstance(v, Val):
            raise CompileError(f"Line {node.lineno}: expected a scalar integer expression, got {type(v).__name__}")
        return v

    def _eval_expr(self, node: ast.AST, env: dict[str, Any], hint: str | None = None) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int)):
                return Val.const(int(node.value))
            raise CompileError(f"Line {node.lineno}: unsupported literal {node.value!r}")

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.globals_map:
                return _lift_const(self.globals_map[node.id], node)
            raise CompileError(f"Line {node.lineno}: unknown variable `{node.id}`")

        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e, env) for e in node.elts)

        if isinstance(node, ast.List):
            return [self._eval_expr(e, env) for e in node.elts]

        if isinstance(node, ast.ListComp):
            return self._eval_comprehension(node.elt, node.generators, env)

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_val(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Not):
                return not_(to_bit(self.b, operand, _short_label(node.operand, env)))
            raise CompileError(f"Line {node.lineno}: unsupported unary operator `{type(node.op).__name__}`")

        if isinstance(node, ast.BinOp):
            left = self._eval_expr(node.left, env)
            right = self._eval_expr(node.right, env)
            return self._apply_binop(node.op, left, right, node)

        if isinstance(node, ast.BoolOp):
            label = hint or _short_label(node, env)
            vals = [self._eval_val(v, env) for v in node.values]
            if isinstance(node.op, ast.And):
                return and_(self.b, *vals, name=label)
            if isinstance(node.op, ast.Or):
                return or_(self.b, *vals, name=label)
            raise CompileError(f"Line {node.lineno}: unsupported boolean operator")

        if isinstance(node, ast.Compare):
            left = self._eval_val(node.left, env)
            parts: list[Val] = []
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_val(comp_node, env)
                label = hint if len(node.ops) == 1 and hint else _short_label(node, env)
                parts.append(self._apply_compare(op, left, right, label, node))
                left = right
            return parts[0] if len(parts) == 1 else and_(self.b, *parts, name=hint or _short_label(node, env))

        if isinstance(node, ast.IfExp):
            cond = self._eval_val(node.test, env, hint=_short_label(node.test, env))
            t_val = self._eval_val(node.body, env)
            e_val = self._eval_val(node.orelse, env)
            return mux(self.b, cond, t_val, e_val, name=hint or _short_label(node, env))

        if isinstance(node, ast.Subscript):
            arr = self._eval_expr(node.value, env)
            if not isinstance(arr, (list, tuple)):
                raise CompileError(f"Line {node.lineno}: cannot index non-sequence")
            if isinstance(node.slice, ast.Slice):
                lo = self._eval_const_int(node.slice.lower, env) if node.slice.lower else None
                hi = self._eval_const_int(node.slice.upper, env) if node.slice.upper else None
                step = self._eval_const_int(node.slice.step, env) if node.slice.step else None
                return list(arr[lo:hi:step])
            idx = self._eval_val(node.slice, env)
            if idx.is_const:
                k = idx.const_value
                if not (0 <= k < len(arr)):
                    raise CompileError(f"Line {node.lineno}: index {k} out of range (length {len(arr)})")
                return arr[k]
            if not all(isinstance(x, Val) for x in arr):
                raise CompileError(f"Line {node.lineno}: dynamic indexing only supports flat integer arrays")
            if idx.lo < 0 or idx.hi >= len(arr):
                raise CompileError(
                    f"Line {node.lineno}: dynamic index range [{idx.lo}, {idx.hi}] "
                    f"may exceed array length {len(arr)}"
                )
            idx_label = _short_label(node.slice, env)
            arr_label = _short_label(node.value, env)
            terms = []
            for k, elem in enumerate(arr):
                is_k = equal(self.b, idx, Val.const(k), name=f"{idx_label}=={k}")
                terms.append(gate(self.b, is_k, elem, name=f"read/{arr_label}[{k}]"))
            expr = sum((t.expr for t in terms), start=Expr())
            return Val(expr, min(x.lo for x in arr), max(x.hi for x in arr))

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name == "list" and len(node.args) == 1:
                seq = self._eval_expr(node.args[0], env)
                if not isinstance(seq, (list, tuple)):
                    raise CompileError(f"Line {node.lineno}: list() expects a sequence")
                return list(seq)
            if fn_name == "len" and len(node.args) == 1:
                seq = self._eval_expr(node.args[0], env)
                if not isinstance(seq, (list, tuple)):
                    raise CompileError(f"Line {node.lineno}: len() expects a sequence")
                return Val.const(len(seq))
            if fn_name == "int" and len(node.args) == 1:
                return self._eval_val(node.args[0], env, hint=hint)
            if fn_name in ("sum", "any", "all") and len(node.args) == 1:
                arg = node.args[0]
                if isinstance(arg, ast.GeneratorExp):
                    items = self._eval_comprehension(arg.elt, arg.generators, env)
                else:
                    seq = self._eval_expr(arg, env)
                    if not isinstance(seq, (list, tuple)):
                        raise CompileError(f"Line {node.lineno}: {fn_name}() expects a sequence or generator")
                    items = list(seq)
                if not all(isinstance(x, Val) for x in items):
                    raise CompileError(f"Line {node.lineno}: {fn_name}() elements must be scalar integers")
                if fn_name == "sum":
                    total = Val.const(0)
                    for item in items:
                        total = total + item
                    return total
                if fn_name == "any":
                    return or_(self.b, *items, name=hint or _short_label(node, env))
                return and_(self.b, *items, name=hint or _short_label(node, env))
            raise CompileError(f"Line {node.lineno}: unsupported call `{fn_name}(...)`")

        raise CompileError(f"Line {node.lineno}: unsupported expression `{type(node).__name__}`")

    def _eval_comprehension(self, elt: ast.AST, generators: list[ast.comprehension], env: dict[str, Any]) -> list[Any]:
        if len(generators) != 1:
            raise CompileError("Only single-loop comprehensions are supported")
        gen = generators[0]
        if gen.ifs:
            raise CompileError("Filtered comprehensions (`if` inside comprehension) are not supported")
        items = []
        sub_env = _copy_env(env)
        for item in self._eval_static_iter(gen.iter, env):
            self._bind_loop_target(gen.target, item, sub_env)
            items.append(self._eval_expr(elt, sub_env))
        return items

    def _apply_binop(self, op: ast.operator, left: Any, right: Any, node: ast.AST) -> Any:
        # Support `[0] * N` static list repetition
        if isinstance(op, ast.Mult) and isinstance(left, list) and isinstance(right, Val) and right.is_const:
            return list(left) * right.const_value
        if not (isinstance(left, Val) and isinstance(right, Val)):
            raise CompileError(f"Line {node.lineno}: arithmetic requires integer operands")
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            if left.is_const:
                return right.scale(left.const_value)
            if right.is_const:
                return left.scale(right.const_value)
            raise CompileError(f"Line {node.lineno}: cannot multiply two runtime values in a ReLU-only network")
        raise CompileError(f"Line {node.lineno}: unsupported operator `{type(op).__name__}`")

    def _apply_compare(self, op: ast.cmpop, left: Val, right: Val, label: str, node: ast.AST) -> Val:
        if isinstance(op, ast.Eq):
            return equal(self.b, left, right, label)
        if isinstance(op, ast.NotEq):
            return not_equal(self.b, left, right, label)
        if isinstance(op, ast.GtE):
            return at_least(self.b, left, right, label)
        if isinstance(op, ast.Lt):
            return less_than(self.b, left, right, label)
        if isinstance(op, ast.LtE):
            return less_equal(self.b, left, right, label)
        if isinstance(op, ast.Gt):
            return greater_than(self.b, left, right, label)
        raise CompileError(f"Line {node.lineno}: unsupported comparison `{type(op).__name__}`")


def compile_fn(
    fn: Callable,
    inputs: dict[str, Int | Array],
    globals_map: dict[str, Any] | None = None,
) -> CompiledFunction:
    """Compile a pure Python function in the reluc subset into an exact ReLU `Network`."""
    merged_globals = dict(getattr(fn, "__globals__", {}))
    if globals_map:
        merged_globals.update(globals_map)
    return _Compiler(fn, inputs, merged_globals).compile()
