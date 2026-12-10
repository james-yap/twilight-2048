"""A tiny library for writing a neural network by hand, one named neuron at a time.

Every neuron computes relu(w . x + b), with weights we choose ourselves. `Builder` collects the neurons, and
`Builder.compile` packs them into ordinary layers: x_next = relu(W x + b), followed by one linear output layer.

Values flow as `Expr`s: a weighted sum of earlier neurons (and inputs) plus a constant. Adding or scaling `Expr`s
creates no neuron. Only `relu` does. This is why a weighted sum never needs its own layer: it is folded into the
weights of whatever neuron reads it.
"""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


class Expr:
    """A weighted sum of nodes (inputs or neurons) plus a constant: sum(w * node) + const."""

    def __init__(self, terms=None, const=0.0):
        self.terms = {node: w for node, w in (terms or {}).items() if w != 0}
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
        assert not isinstance(factor, Expr), "the network has no products of two values"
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
    depth: int  # 0 for an input; a neuron is one deeper than the deepest node it reads


class Builder:
    def __init__(self):
        self.nodes = []
        self.names = set()
        self.outputs = {}
        self.labels = {}  # named Exprs that aren't neurons, shown by trace()
        self._relu_cache = {}

    def _unique(self, name):
        unique, count = name, 1
        while unique in self.names:
            count += 1
            unique = f"{name}#{count}"
        self.names.add(unique)
        return unique

    def input(self, name):
        self.nodes.append(Node(self._unique(name), None, 0))
        return Expr({len(self.nodes) - 1: 1.0})

    def relu(self, expr, name):
        """A new neuron relu(expr). A constant folds, and the same weighted sum twice reuses one neuron."""
        expr = Expr.lift(expr)
        if expr.is_constant():
            return Expr(const=max(0.0, expr.const))
        key = expr.key()
        if key not in self._relu_cache:
            depth = 1 + max(self.nodes[node].depth for node in expr.terms)
            self.nodes.append(Node(self._unique(name), expr, depth))
            self._relu_cache[key] = Expr({len(self.nodes) - 1: 1.0})
        return self._relu_cache[key]

    def label(self, name, expr):
        self.labels[name] = Expr.lift(expr)
        return expr

    def output(self, name, expr):
        self.outputs[name] = Expr.lift(expr)

    def compile(self):
        return Network(self)


class Network:
    """The neurons of a Builder packed into layers.

    Layer 0 is the input vector. Layer L holds the neurons of depth L, plus a copy of every earlier value that a
    later layer still reads. A copy is a neuron relu(1 * x) = x, which is exact because every value is >= 0: inputs
    must be >= 0, and every neuron is a ReLU. The output layer is linear: out = W_out x + b_out, with no ReLU.
    """

    def __init__(self, builder):
        nodes = builder.nodes
        self.nodes = nodes
        self.labels = builder.labels
        self.outputs = builder.outputs
        self.input_names = [n.name for n in nodes if n.expr is None]
        self.output_names = list(builder.outputs)
        depth = max(n.depth for n in nodes)

        # The last layer that reads each node. The output layer counts as layer depth + 1.
        last_use = {i: n.depth for i, n in enumerate(nodes)}
        for n in nodes:
            if n.expr is not None:
                for i in n.expr.terms:
                    last_use[i] = max(last_use[i], n.depth)
        for expr in builder.outputs.values():
            for i in expr.terms:
                last_use[i] = depth + 1

        # Which node sits at which row of each layer, and whether the row is a copy.
        inputs = [i for i, n in enumerate(nodes) if n.expr is None]
        self.layer_rows = [inputs]
        self.layer_copies = [[False] * len(inputs)]
        for layer in range(1, depth + 1):
            fresh = [i for i, n in enumerate(nodes) if n.depth == layer]
            copies = [i for i, n in enumerate(nodes) if n.depth < layer and last_use[i] > layer]
            self.layer_rows.append(fresh + copies)
            self.layer_copies.append([False] * len(fresh) + [True] * len(copies))

        self.weights, self.biases = [], []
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

    def run(self, inputs):
        """Runs a batch. `inputs` maps every input name to an array of shape (batch,). Returns the same for outputs."""
        x = np.stack([np.asarray(inputs[name], dtype=np.float32) for name in self.input_names])
        assert (x >= 0).all(), "inputs must be >= 0, so that copying a value through a ReLU keeps it"
        for W, b in zip(self.weights, self.biases):
            x = np.maximum(0.0, W @ x + b[:, None])
        out = self.output_weights @ x + self.output_biases[:, None]
        return dict(zip(self.output_names, out))

    def _eval(self, inputs):
        """Evaluates every node one by one, in the order they were built, for one example."""
        values = []
        for node in self.nodes:
            if node.expr is None:
                values.append(float(inputs[node.name]))
            else:
                values.append(max(0.0, self._value(node.expr, values)))
        return values

    def trace(self, inputs):
        """Evaluates every neuron one by one, in the order they were built, for one example.

        Returns the value of every neuron, label and output by name (outputs win when a name is shared). This is
        the slow, readable way to run the network, and it gives the same values as `run`.
        """
        values = self._eval(inputs)
        named = {node.name: value for node, value in zip(self.nodes, values)}
        named.update({name: self._value(expr, values) for name, expr in self.labels.items()})
        named.update({name: self._value(expr, values) for name, expr in self.outputs.items()})
        return named

    def _graph_values(self, inputs):
        """Every graph node's value keyed by its graph id, keeping inputs, neurons and outputs distinct."""
        values = self._eval(inputs)
        by_id = {str(i): value for i, value in enumerate(values)}
        by_id.update({f"out:{name}": self._value(expr, values) for name, expr in self.outputs.items()})
        return by_id

    @staticmethod
    def _value(expr, values):
        return sum(w * values[i] for i, w in expr.terms.items()) + expr.const

    def write_gexf(self, inputs, path):
        """Writes the network as a graph for Gephi, with each node's value for one example.

        A node is an input, a neuron or an output; an edge is a weight. Copies are left out: an edge goes straight
        from the node that computes a value to the node that reads it. Each node has its `value` and `active`
        (1 if the value isn't 0), so Gephi can colour what fired on this example.
        """
        values = self._graph_values(inputs)
        root = ET.Element("gexf", xmlns="http://gexf.net/1.3", version="1.3")
        root.set("xmlns:viz", "http://gexf.net/1.3/viz")
        graph = ET.SubElement(root, "graph", defaultedgetype="directed")
        attributes = ET.SubElement(graph, "attributes", {"class": "node"})
        ET.SubElement(attributes, "attribute", id="depth", title="depth", type="integer")
        ET.SubElement(attributes, "attribute", id="value", title="value", type="double")
        ET.SubElement(attributes, "attribute", id="active", title="active", type="integer")
        nodes, edges = ET.SubElement(graph, "nodes"), ET.SubElement(graph, "edges")

        for node_id, name, depth, expr, x, y in self._graph_layout():
            node = ET.SubElement(nodes, "node", id=node_id, label=name)
            attvalues = ET.SubElement(node, "attvalues")
            for key, value in {"depth": depth, **self._gephi_values(values[node_id])}.items():
                ET.SubElement(attvalues, "attvalue", {"for": key, "value": str(value)})
            ET.SubElement(node, "viz:position", x=str(x), y=str(y), z="0")
            ET.SubElement(node, "viz:size", value="5")
            for i, w in (expr.terms if expr is not None else {}).items():
                ET.SubElement(edges, "edge", id=str(len(edges)), source=str(i), target=node_id, weight=str(w))
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    def gephi_update(self, inputs):
        """The same values as a Graph Streaming event for Gephi: change the `value` and `active` of every node."""
        return {"cn": {node_id: self._gephi_values(value) for node_id, value in self._graph_values(inputs).items()}}

    @staticmethod
    def _gephi_values(value):
        return {"value": value, "active": int(value != 0)}

    def _graph_nodes(self):
        """Every input, neuron and output as (id, name, depth, expr). The outputs sit one past the deepest neuron."""
        for i, node in enumerate(self.nodes):
            yield str(i), node.name, node.depth, node.expr
        last = max(node.depth for node in self.nodes) + 1
        for name, expr in self.outputs.items():
            yield f"out:{name}", name, last, expr

    def _graph_layout(self, column_gap=120, row_gap=20):
        """Every node as (id, name, depth, expr, x, y): one column per depth, each column centred on y = 0.

        Within a column, a neuron is placed by the mean height of the nodes it reads, so most edges stay short and
        few cross. The inputs and the outputs keep their order.
        """
        columns = {}
        for entry in self._graph_nodes():
            columns.setdefault(entry[2], []).append(entry)
        last = max(columns)
        heights = {}
        for depth in sorted(columns):
            column = columns[depth]
            if 0 < depth < last:
                column.sort(key=lambda entry: sum(heights[str(i)] for i in entry[3].terms) / len(entry[3].terms))
            for row, (node_id, name, _, expr) in enumerate(column):
                heights[node_id] = (row - (len(column) - 1) / 2) * row_gap
                yield node_id, name, depth, expr, depth * column_gap, heights[node_id]

    def summary(self):
        """Per layer: the number of neurons computed there, and the number of copied values."""
        return [
            {"layer": layer, "neurons": copies.count(False), "copies": copies.count(True)}
            for layer, copies in enumerate(self.layer_copies)
            if layer > 0
        ]
