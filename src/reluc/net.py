"""DAG-to-layer backend for exact ReLU neural networks.

Every neuron computes relu(w . x + b). `Builder` collects named neurons and deduplicates
identical ReLUs; `Builder.compile()` schedules them by depth into ordinary dense layers
`x_next = relu(W x + b)` followed by one linear output layer.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


class Expr:
    """A weighted sum of nodes (inputs or ReLU neurons) plus a constant: sum(w * node) + const."""

    def __init__(self, terms=None, const=0.0):
        self.terms = {node: float(w) for node, w in (terms or {}).items() if w != 0}
        self.const = float(const)

    @staticmethod
    def lift(value):
        return value if isinstance(value, Expr) else Expr(const=value)

    def __add__(self, other):
        other = Expr.lift(other)
        terms = dict(self.terms)
        for node, w in other.terms.items():
            terms[node] = terms.get(node, 0.0) + w
        return Expr(terms, self.const + other.const)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -Expr.lift(other)

    def __rsub__(self, other):
        return Expr.lift(other) - self

    def __mul__(self, factor):
        assert not isinstance(factor, Expr), "the network has no products of two runtime values"
        return Expr({node: w * factor for node, w in self.terms.items()}, self.const * factor)

    __rmul__ = __mul__

    def is_constant(self):
        return not self.terms

    def key(self):
        return (tuple(sorted(self.terms.items())), self.const)


@dataclass
class Node:
    name: str
    expr: Expr | None  # None for an input
    depth: int  # 0 for an input; 1 + max(dep depths) for a neuron
    origin: str = ""  # source location / compiler step that emitted this node


class Builder:
    def __init__(self):
        self.nodes: list[Node] = []
        self.names: set[str] = set()
        self.outputs: dict[str, Expr] = {}
        self.labels: dict[str, Expr] = {}
        self._relu_cache: dict[tuple, Expr] = {}
        self._origin_stack: list[str] = []

    @contextmanager
    def origin(self, tag: str):
        self._origin_stack.append(tag)
        try:
            yield
        finally:
            self._origin_stack.pop()

    @property
    def current_origin(self) -> str:
        return self._origin_stack[-1] if self._origin_stack else ""

    def _unique(self, name: str) -> str:
        unique, count = name, 1
        while unique in self.names:
            count += 1
            unique = f"{name}#{count}"
        self.names.add(unique)
        return unique

    def input(self, name: str) -> Expr:
        self.nodes.append(Node(self._unique(name), None, 0, self.current_origin))
        return Expr({len(self.nodes) - 1: 1.0})

    def relu(self, expr, name: str) -> Expr:
        """Create a neuron relu(expr), folding constants and reusing identical neurons."""
        expr = Expr.lift(expr)
        if expr.is_constant():
            return Expr(const=max(0.0, expr.const))
        key = expr.key()
        if key not in self._relu_cache:
            depth = 1 + max(self.nodes[node].depth for node in expr.terms)
            self.nodes.append(Node(self._unique(name), expr, depth, self.current_origin))
            self._relu_cache[key] = Expr({len(self.nodes) - 1: 1.0})
        return self._relu_cache[key]

    def label(self, name: str, expr) -> Expr:
        expr = Expr.lift(expr)
        self.labels[name] = expr
        return expr

    def output(self, name: str, expr) -> None:
        self.outputs[name] = Expr.lift(expr)

    def compile(self) -> "Network":
        return Network(self)


class Network:
    """Compiled feedforward ReLU network: dense `relu(W x + b)` layers + one linear output layer.

    Values needed by a later layer are carried forward by identity copy neurons `relu(1 * x) = x`,
    which is exact because all inputs are >= 0 and every hidden neuron is a ReLU output (>= 0).
    """

    def __init__(self, builder: Builder):
        nodes = builder.nodes
        self.nodes = nodes
        self.labels = builder.labels
        self.outputs = builder.outputs
        self.input_names = [n.name for n in nodes if n.expr is None]
        self.output_names = list(builder.outputs)
        depth = max((n.depth for n in nodes), default=0)

        # Last layer that reads each node (the linear output layer counts as depth + 1).
        last_use = {i: n.depth for i, n in enumerate(nodes)}
        for n in nodes:
            if n.expr is not None:
                for i in n.expr.terms:
                    last_use[i] = max(last_use[i], n.depth)
        for expr in builder.outputs.values():
            for i in expr.terms:
                last_use[i] = depth + 1

        inputs = [i for i, n in enumerate(nodes) if n.expr is None]
        self.layer_rows = [inputs]
        self.layer_copies = [[False] * len(inputs)]
        for layer in range(1, depth + 1):
            fresh = [i for i, n in enumerate(nodes) if n.depth == layer]
            copies = [i for i, n in enumerate(nodes) if n.depth < layer and last_use[i] > layer]
            self.layer_rows.append(fresh + copies)
            self.layer_copies.append([False] * len(fresh) + [True] * len(copies))

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for layer in range(1, depth + 1):
            previous = {node: row for row, node in enumerate(self.layer_rows[layer - 1])}
            rows = self.layer_rows[layer]
            W = np.zeros((len(rows), len(previous)), dtype=np.float32)
            b = np.zeros(len(rows), dtype=np.float32)
            for row, (node, copy) in enumerate(zip(rows, self.layer_copies[layer])):
                if copy:
                    W[row, previous[node]] = 1.0
                else:
                    for i, w in nodes[node].expr.terms.items():
                        W[row, previous[i]] = w
                    b[row] = nodes[node].expr.const
            self.weights.append(W)
            self.biases.append(b)

        last = {node: row for row, node in enumerate(self.layer_rows[-1])}
        self.output_weights = np.zeros((len(self.output_names), len(last)), dtype=np.float32)
        self.output_biases = np.zeros(len(self.output_names), dtype=np.float32)
        for row, expr in enumerate(builder.outputs.values()):
            for i, w in expr.terms.items():
                self.output_weights[row, last[i]] = w
            self.output_biases[row] = expr.const

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run a batch. Each entry in `inputs` has shape (batch,). Returns the same for outputs."""
        x = np.stack([np.asarray(inputs[name], dtype=np.float32) for name in self.input_names])
        assert (x >= 0).all(), "network inputs must be >= 0 so copy neurons stay exact"
        for W, b in zip(self.weights, self.biases):
            x = np.maximum(0.0, W @ x + b[:, None])
        out = self.output_weights @ x + self.output_biases[:, None]
        return dict(zip(self.output_names, out))

    def _eval(self, inputs: dict[str, float]) -> list[float]:
        values: list[float] = []
        for node in self.nodes:
            if node.expr is None:
                values.append(float(inputs[node.name]))
            else:
                values.append(max(0.0, self._value(node.expr, values)))
        return values

    def trace(self, inputs: dict[str, float]) -> dict[str, float]:
        """Evaluate every node, label, and output by name for a single example."""
        values = self._eval(inputs)
        named = {node.name: value for node, value in zip(self.nodes, values)}
        named.update({name: self._value(expr, values) for name, expr in self.labels.items()})
        named.update({name: self._value(expr, values) for name, expr in self.outputs.items()})
        return named

    def _graph_values(self, inputs: dict[str, float]) -> dict[str, float]:
        values = self._eval(inputs)
        by_id = {str(i): value for i, value in enumerate(values)}
        by_id.update({f"out:{name}": self._value(expr, values) for name, expr in self.outputs.items()})
        return by_id

    @staticmethod
    def _value(expr: Expr, values: list[float]) -> float:
        return sum(w * values[i] for i, w in expr.terms.items()) + expr.const

    def write_gexf(self, inputs: dict[str, float] | None, path: str) -> None:
        """Write the DAG as a GEXF graph for Gephi (copy neurons omitted for readability).

        If `inputs` is None, every node starts with value=0 and active=0.
        """
        values = self._graph_values(inputs) if inputs is not None else {}
        root = ET.Element("gexf", xmlns="http://gexf.net/1.3", version="1.3")
        root.set("xmlns:viz", "http://gexf.net/1.3/viz")
        graph = ET.SubElement(root, "graph", defaultedgetype="directed")
        node_attrs = ET.SubElement(graph, "attributes", {"class": "node"})
        ET.SubElement(node_attrs, "attribute", id="depth", title="depth", type="integer")
        ET.SubElement(node_attrs, "attribute", id="bias", title="bias", type="double")
        ET.SubElement(node_attrs, "attribute", id="value", title="value", type="double")
        ET.SubElement(node_attrs, "attribute", id="active", title="active", type="integer")
        edge_attrs = ET.SubElement(graph, "attributes", {"class": "edge"})
        ET.SubElement(edge_attrs, "attribute", id="w", title="w", type="double")
        nodes, edges = ET.SubElement(graph, "nodes"), ET.SubElement(graph, "edges")

        for node_id, name, depth, expr, x, y in self._graph_layout():
            bias = expr.const if expr is not None else 0.0
            node = ET.SubElement(nodes, "node", id=node_id, label=name)
            attvalues = ET.SubElement(node, "attvalues")
            for key, value in {"depth": depth, "bias": bias, **self._gephi_values(values.get(node_id, 0.0))}.items():
                ET.SubElement(attvalues, "attvalue", {"for": key, "value": str(value)})
            ET.SubElement(node, "viz:position", x=str(x), y=str(y), z="0")
            ET.SubElement(node, "viz:size", value="5")
            for i, w in (expr.terms if expr is not None else {}).items():
                edge = ET.SubElement(
                    edges,
                    "edge",
                    id=str(len(edges)),
                    source=str(i),
                    target=node_id,
                    label=f"{w:+g}",
                    weight=str(abs(w)),
                )
                edge_vals = ET.SubElement(edge, "attvalues")
                ET.SubElement(edge_vals, "attvalue", {"for": "w", "value": str(w)})
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    def gephi_update(self, inputs: dict[str, float]) -> dict:
        """Return a Gephi Graph Streaming `cn` event updating `value` and `active` for every node."""
        return {"cn": {node_id: self._gephi_values(value) for node_id, value in self._graph_values(inputs).items()}}

    def gephi_clear(self) -> dict:
        """Return a Gephi Graph Streaming `cn` event resetting every node to value=0, active=0."""
        return {"cn": {node_id: self._gephi_values(0.0) for node_id, *_ in self._graph_nodes()}}

    @staticmethod
    def _gephi_values(value: float) -> dict[str, float | int]:
        return {"value": value, "active": int(value != 0)}

    def _graph_nodes(self):
        for i, node in enumerate(self.nodes):
            yield str(i), node.name, node.depth, node.expr
        last = max((node.depth for node in self.nodes), default=0) + 1
        for name, expr in self.outputs.items():
            yield f"out:{name}", name, last, expr

    def _graph_layout(self, column_gap=140, row_gap=24):
        columns: dict[int, list] = {}
        for entry in self._graph_nodes():
            columns.setdefault(entry[2], []).append(entry)
        last = max(columns)
        heights: dict[str, float] = {}
        for depth in sorted(columns):
            column = columns[depth]
            if 0 < depth < last:
                column.sort(key=lambda e: sum(heights[str(i)] for i in e[3].terms) / len(e[3].terms))
            for row, (node_id, name, _, expr) in enumerate(column):
                heights[node_id] = (row - (len(column) - 1) / 2) * row_gap
                yield node_id, name, depth, expr, depth * column_gap, heights[node_id]

    def summary(self) -> list[dict[str, int]]:
        """Per hidden layer: number of fresh neurons and number of identity copy neurons."""
        return [
            {"layer": layer, "neurons": copies.count(False), "copies": copies.count(True)}
            for layer, copies in enumerate(self.layer_copies)
            if layer > 0
        ]

    def stats(self) -> dict:
        """Aggregate size metrics for reporting and documentation."""
        layers = self.summary()
        neurons = sum(l["neurons"] for l in layers)
        copies = sum(l["copies"] for l in layers)
        all_matrices = [*self.weights, self.output_weights]
        all_biases = [*self.biases, self.output_biases]
        params = sum(m.size for m in all_matrices) + sum(v.size for v in all_biases)
        nonzeros = sum(int(np.count_nonzero(m)) for m in all_matrices) + sum(
            int(np.count_nonzero(v)) for v in all_biases
        )
        return {
            "inputs": len(self.input_names),
            "outputs": len(self.output_names),
            "neurons": neurons,
            "copies": copies,
            "hidden_layers": len(layers),
            "parameters": params,
            "nonzero_parameters": nonzeros,
            "layers": layers,
        }
