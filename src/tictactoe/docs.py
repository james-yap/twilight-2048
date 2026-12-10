"""Generate a standalone HTML reference for the `reluc` compiler and compiled Tic-Tac-Toe network.

    uv run ttt-docs [--out docs/reluc.html]

Every table, neuron count, layer shape, AST tree, and trace example is generated live
from compiling `tictactoe.rules.step`.
"""

import argparse
import ast
from html import escape
from pathlib import Path

import numpy as np

from reluc import Array, GATE_SPECS, LANGUAGE_SUBSET
from tictactoe.rules import compile_game


def _render_ast_node(node: ast.AST, field_label: str = "", depth: int = 0) -> str:
    """Recursively render a Python AST node as clean collapsible <details> elements."""
    prefix = f'<span class="ast-field">{escape(field_label)}=</span>' if field_label else ""
    kind = type(node).__name__
    lineno = getattr(node, "lineno", None)
    loc = f'<span class="ast-loc">L{lineno}</span>' if lineno is not None else ""

    # Leaf or compact scalar attributes vs child AST nodes
    inline_parts: list[str] = []
    child_blocks: list[str] = []

    for name, value in ast.iter_fields(node):
        if name == "ctx":
            continue  # Load/Store context adds noise without changing lowering
        if isinstance(value, ast.AST):
            child_blocks.append(_render_ast_node(value, name, depth + 1))
        elif isinstance(value, list):
            if not value:
                continue
            if all(isinstance(x, ast.AST) for x in value):
                items = "".join(_render_ast_node(x, f"{name}[{i}]", depth + 2) for i, x in enumerate(value))
                open_attr = " open" if depth < 2 else ""
                child_blocks.append(
                    f'<details class="ast-node"{open_attr}>'
                    f'<summary><span class="ast-field">{escape(name)}</span>'
                    f'<span class="ast-meta">[{len(value)}]</span></summary>'
                    f'<div class="ast-children">{items}</div></details>'
                )
            else:
                inline_parts.append(f'<span class="ast-field">{escape(name)}=</span>{escape(repr(value))}')
        elif value is not None:
            inline_parts.append(
                f'<span class="ast-field">{escape(name)}=</span>'
                f'<span class="ast-lit">{escape(repr(value))}</span>'
            )

    inline_html = (" " + ", ".join(inline_parts)) if inline_parts else ""
    if not child_blocks:
        return (
            f'<div class="ast-leaf">{prefix}<span class="ast-kind">{escape(kind)}</span>'
            f'{inline_html} {loc}</div>'
        )
    open_attr = " open" if depth < 2 else ""
    return (
        f'<details class="ast-node"{open_attr}>'
        f'<summary>{prefix}<span class="ast-kind">{escape(kind)}</span>{inline_html} {loc}</summary>'
        f'<div class="ast-children">{"".join(child_blocks)}</div>'
        f"</details>"
    )


def _render_pipeline_svg(stats: dict) -> str:
    return f"""
<svg class="pipeline" viewBox="0 0 860 110" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="reluc compilation pipeline">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#59636e"/>
    </marker>
  </defs>
  <g font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">
    <rect x="4" y="16" width="184" height="74" rx="4" fill="#f6f8fa" stroke="#d0d7de"/>
    <text x="96" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2328">1. Python source</text>
    <text x="96" y="62" text-anchor="middle" font-size="11.5" fill="#59636e">tictactoe.rules.step</text>
    <text x="96" y="78" text-anchor="middle" font-size="11" fill="#59636e">(also the oracle)</text>

    <line x1="188" y1="53" x2="220" y2="53" stroke="#59636e" stroke-width="1.5" marker-end="url(#arrow)"/>

    <rect x="224" y="16" width="184" height="74" rx="4" fill="#f6f8fa" stroke="#d0d7de"/>
    <text x="316" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2328">2. AST frontend</text>
    <text x="316" y="62" text-anchor="middle" font-size="11.5" fill="#59636e">reluc.frontend</text>
    <text x="316" y="78" text-anchor="middle" font-size="11" fill="#59636e">unroll, mux, bounds [lo, hi]</text>

    <line x1="408" y1="53" x2="440" y2="53" stroke="#59636e" stroke-width="1.5" marker-end="url(#arrow)"/>

    <rect x="444" y="16" width="184" height="74" rx="4" fill="#f6f8fa" stroke="#d0d7de"/>
    <text x="536" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2328">3. ReLU gate DAG</text>
    <text x="536" y="62" text-anchor="middle" font-size="11.5" fill="#59636e">reluc.gates + Builder</text>
    <text x="536" y="78" text-anchor="middle" font-size="11" fill="#59636e">{stats['neurons']} deduplicated ReLUs</text>

    <line x1="628" y1="53" x2="660" y2="53" stroke="#59636e" stroke-width="1.5" marker-end="url(#arrow)"/>

    <rect x="664" y="16" width="192" height="74" rx="4" fill="#f6f8fa" stroke="#d0d7de"/>
    <text x="760" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2328">4. Dense layers</text>
    <text x="760" y="62" text-anchor="middle" font-size="11.5" fill="#59636e">reluc.net.Network</text>
    <text x="760" y="78" text-anchor="middle" font-size="11" fill="#59636e">{stats['hidden_layers']} ReLU + 1 linear layer</text>
  </g>
</svg>
"""


def build_html() -> str:
    compiled = compile_game()
    net = compiled.network
    stats = net.stats()

    # 1. Language subset rows
    subset_rows = "\n".join(
        f"<tr><td>{escape(kind)}</td><td><code>{escape(syntax)}</code></td><td>{escape(desc)}</td></tr>"
        for kind, syntax, desc in LANGUAGE_SUBSET
    )

    # 2. Gate lowering rows
    gate_rows = "\n".join(
        f"<tr>"
        f"<td><code>{escape(g['operator'])}</code></td>"
        f"<td>{escape(g['category'])}</td>"
        f"<td><code>{escape(g['formula'])}</code></td>"
        f"<td class=\"num\">{escape(g['neurons'])}</td>"
        f"<td>{escape(g['notes'])}</td>"
        f"</tr>"
        for g in GATE_SPECS
    )

    # 3. Input / output schema tables
    in_rows = []
    for name, spec in compiled.input_schema.items():
        if isinstance(spec, Array):
            shape = f"list[{spec.length}]"
            nodes = f"{name}0 .. {name}{spec.length - 1}"
        else:
            shape = "scalar"
            nodes = name
        in_rows.append(
            f"<tr><td><code>{escape(name)}</code></td><td>{shape}</td>"
            f"<td class=\"num\">[{spec.lo}, {spec.hi}]</td><td><code>{escape(nodes)}</code></td></tr>"
        )

    out_rows = []
    for name, spec in compiled.output_schema.items():
        shape = "scalar" if spec.length is None else f"list[{spec.length}]"
        nodes = name if spec.length is None else f"{name}0 .. {name}{spec.length - 1}"
        out_rows.append(
            f"<tr><td><code>{escape(name)}</code></td><td>{shape}</td>"
            f"<td class=\"num\">[{spec.lo}, {spec.hi}]</td><td><code>{escape(nodes)}</code></td></tr>"
        )

    # 4. Statement-to-neuron mapping
    stmt_rows = []
    for s in compiled.statements:
        loc = f"L{s.lineno}" if s.lineno == s.end_lineno else f"L{s.lineno}–{s.end_lineno}"
        depth_str = "—" if s.depth_min is None else (
            f"{s.depth_min}" if s.depth_min == s.depth_max else f"{s.depth_min}–{s.depth_max}"
        )
        if s.neurons:
            neuron_list = ", ".join(f"<code>{escape(n)}</code>" for n in s.neurons)
            detail = (
                f'<details><summary>{len(s.neurons)} neuron{"s" if len(s.neurons) != 1 else ""}</summary>'
                f'<div class="neuron-list">{neuron_list}</div></details>'
            )
        else:
            detail = '<span class="muted">0 (linear / constant)</span>'
        stmt_rows.append(
            f"<tr>"
            f"<td class=\"num\"><code>{loc}</code></td>"
            f"<td><code>{escape(s.ast_kind)}</code></td>"
            f"<td><pre class=\"inline-code\">{escape(s.code)}</pre></td>"
            f"<td class=\"num\">{depth_str}</td>"
            f"<td>{detail}</td>"
            f"</tr>"
        )

    # 5. Layer-by-layer table
    max_width = max((l["neurons"] + l["copies"] for l in stats["layers"]), default=1)
    layer_rows = []
    for idx, layer in enumerate(stats["layers"]):
        W = net.weights[idx]
        b = net.biases[idx]
        nz = int(np.count_nonzero(W)) + int(np.count_nonzero(b))
        fresh_pct = 100.0 * layer["neurons"] / max_width
        copy_pct = 100.0 * layer["copies"] / max_width
        layer_rows.append(
            f"<tr>"
            f"<td class=\"num\">{layer['layer']}</td>"
            f"<td class=\"num\">{layer['neurons']}</td>"
            f"<td class=\"num\">{layer['copies']}</td>"
            f"<td class=\"num\"><code>{W.shape[0]} &times; {W.shape[1]}</code></td>"
            f"<td class=\"num\">{nz}</td>"
            f"<td class=\"bar-cell\">"
            f'<div class="bar"><span class="bar-fresh" style="width:{fresh_pct:.1f}%"></span>'
            f'<span class="bar-copy" style="width:{copy_pct:.1f}%"></span></div>'
            f"</td></tr>"
        )
    out_nz = int(np.count_nonzero(net.output_weights)) + int(np.count_nonzero(net.output_biases))
    layer_rows.append(
        f"<tr class=\"out-row\">"
        f"<td class=\"num\">out (linear)</td>"
        f"<td class=\"num\">{stats['outputs']}</td>"
        f"<td class=\"num\">0</td>"
        f"<td class=\"num\"><code>{net.output_weights.shape[0]} &times; {net.output_weights.shape[1]}</code></td>"
        f"<td class=\"num\">{out_nz}</td>"
        f"<td class=\"bar-cell\"><span class=\"muted\">linear projection (no ReLU)</span></td>"
        f"</tr>"
    )

    # 6. Worked trace example (two moves: X plays center 4, then O plays corner 0)
    ex1_in = {"board": [0, 0, 0, 0, 0, 0, 0, 0, 0], "player": 1, "move": 4}
    ex1_flat = compiled.pack_one(**ex1_in)
    ex1_trace = compiled.network.trace(ex1_flat)
    ex1_out = compiled.call(**ex1_in)
    ex1_active = sum(1 for n in net.nodes if n.expr is not None and ex1_trace[n.name] != 0)

    ex2_in = {"board": ex1_out["board"], "player": ex1_out["player"], "move": 4}  # illegal repeat on center!
    ex2_flat = compiled.pack_one(**ex2_in)
    ex2_trace = compiled.network.trace(ex2_flat)
    ex2_out = compiled.call(**ex2_in)
    ex2_active = sum(1 for n in net.nodes if n.expr is not None and ex2_trace[n.name] != 0)

    trace_keys = [
        "x_won_before",
        "o_won_before",
        "empty_before",
        "was_over",
        "legal",
        "x_wins",
        "o_wins",
        "winner",
        "empty_after",
        "draw",
        "game_over",
        "next_player",
    ]
    trace_rows = "\n".join(
        f"<tr><td><code>{escape(k)}</code></td>"
        f"<td class=\"num\">{int(round(ex1_trace[k]))}</td>"
        f"<td class=\"num\">{int(round(ex2_trace[k]))}</td></tr>"
        for k in trace_keys
        if k in ex1_trace
    )

    # 7. AST tree HTML
    ast_html = _render_ast_node(compiled.tree)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>reluc Compiler &amp; Tic-Tac-Toe Network Reference</title>
  <style>
    :root {{
      --bg: #ffffff;
      --surface: #f6f8fa;
      --border: #d0d7de;
      --border-soft: #eaeef2;
      --ink: #1f2328;
      --muted: #59636e;
      --accent: #0969da;
      --fresh: #1f6feb;
      --copy: #b6d0f7;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 14.5px;
      line-height: 1.55;
    }}
    .layout {{
      display: grid;
      grid-template-columns: 220px minmax(0, 1fr);
      max-width: 1240px;
      margin: 0 auto;
    }}
    nav {{
      position: sticky;
      top: 0;
      align-self: start;
      height: 100vh;
      overflow-y: auto;
      padding: 28px 20px;
      border-right: 1px solid var(--border-soft);
      font-size: 13px;
    }}
    nav .nav-title {{
      font-weight: 600;
      margin-bottom: 12px;
      color: var(--ink);
    }}
    nav ul {{
      list-style: none;
      margin: 0;
      padding: 0;
    }}
    nav li {{ margin: 6px 0; }}
    nav a {{
      color: var(--muted);
      text-decoration: none;
    }}
    nav a:hover {{
      color: var(--accent);
      text-decoration: underline;
    }}
    main {{
      padding: 28px 40px 64px;
      max-width: 980px;
    }}
    h1 {{
      font-size: 26px;
      font-weight: 600;
      margin: 0 0 8px;
      letter-spacing: -0.01em;
    }}
    .lead {{
      color: var(--muted);
      margin: 0 0 24px;
    }}
    h2 {{
      font-size: 18px;
      font-weight: 600;
      margin: 36px 0 12px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border-soft);
    }}
    h3 {{
      font-size: 14.5px;
      font-weight: 600;
      margin: 20px 0 8px;
    }}
    p {{ margin: 0 0 12px; }}
    code, pre {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
    }}
    code {{
      background: var(--surface);
      padding: 1px 4px;
      border-radius: 3px;
    }}
    pre {{
      margin: 0;
      padding: 12px 14px;
      background: var(--surface);
      border: 1px solid var(--border-soft);
      border-radius: 4px;
      overflow-x: auto;
      line-height: 1.45;
    }}
    pre.inline-code {{
      padding: 4px 8px;
      border: none;
      background: transparent;
      white-space: pre-wrap;
      font-size: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0 20px;
      font-size: 13.5px;
    }}
    th, td {{
      text-align: left;
      vertical-align: top;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border-soft);
    }}
    th {{
      background: var(--surface);
      font-weight: 600;
      border-bottom: 1px solid var(--border);
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    .muted {{ color: var(--muted); }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      margin: 16px 0 24px;
    }}
    .metric {{
      padding: 12px 14px;
      border-right: 1px solid var(--border-soft);
    }}
    .metric:last-child {{ border-right: none; }}
    .metric-val {{
      font-size: 20px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }}
    .metric-label {{
      font-size: 12px;
      color: var(--muted);
    }}
    .pipeline {{
      width: 100%;
      height: auto;
      margin: 12px 0 20px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }}
    .neuron-list {{
      margin-top: 6px;
      line-height: 1.8;
      font-size: 12px;
    }}
    details summary {{
      cursor: pointer;
      color: var(--accent);
    }}
    .bar-cell {{ width: 220px; vertical-align: middle; }}
    .bar {{
      display: flex;
      height: 10px;
      background: var(--surface);
      border-radius: 2px;
      overflow: hidden;
    }}
    .bar-fresh {{ background: var(--fresh); display: block; }}
    .bar-copy {{ background: var(--copy); display: block; }}
    .legend {{
      display: flex;
      gap: 16px;
      font-size: 12.5px;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .swatch {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      vertical-align: -1px;
      margin-right: 5px;
    }}
    .out-row td {{ background: var(--surface); font-weight: 500; }}
    .ast-controls {{
      display: flex;
      gap: 8px;
      align-items: center;
      margin-bottom: 10px;
    }}
    .ast-controls button {{
      padding: 4px 10px;
      font-size: 12.5px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      border-radius: 4px;
      cursor: pointer;
    }}
    .ast-controls button:hover {{ background: #eaeef2; }}
    .ast-controls input {{
      padding: 4px 8px;
      font-size: 12.5px;
      border: 1px solid var(--border);
      border-radius: 4px;
      width: 220px;
    }}
    .ast-tree {{
      padding: 12px 14px;
      background: var(--surface);
      border: 1px solid var(--border-soft);
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      line-height: 1.5;
      overflow-x: auto;
    }}
    .ast-node summary {{
      color: var(--ink);
      list-style-position: outside;
    }}
    .ast-children {{
      margin-left: 18px;
      padding-left: 10px;
      border-left: 1px solid var(--border);
    }}
    .ast-leaf {{ padding: 1px 0; }}
    .ast-kind {{ font-weight: 600; color: #0550ae; }}
    .ast-field {{ color: var(--muted); }}
    .ast-lit {{ color: #116329; }}
    .ast-meta {{ color: var(--muted); margin-left: 4px; }}
    .ast-loc {{ color: var(--muted); font-size: 11px; margin-left: 6px; }}
    .ast-hit {{ background: #fff8c5; border-radius: 2px; }}
    @media (max-width: 860px) {{
      .layout {{ grid-template-columns: 1fr; }}
      nav {{ position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border-soft); }}
      main {{ padding: 20px; }}
      .metrics, .two-col {{ grid-template-columns: 1fr 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="layout">
    <nav aria-label="Sections">
      <div class="nav-title">reluc Reference</div>
      <ul>
        <li><a href="#overview">Overview</a></li>
        <li><a href="#subset">Python subset</a></li>
        <li><a href="#gates">Operator lowering</a></li>
        <li><a href="#io">Input / output mapping</a></li>
        <li><a href="#statements">Source-to-neuron map</a></li>
        <li><a href="#ast">Parsed AST</a></li>
        <li><a href="#layers">Layer structure</a></li>
        <li><a href="#trace">Worked trace</a></li>
        <li><a href="#source">Full source</a></li>
      </ul>
    </nav>

    <main>
      <h1>reluc Compiler &amp; Tic-Tac-Toe Network Reference</h1>
      <p class="lead">
        Exact lowering from a bounded Python function (<code>tictactoe.rules.step</code>) through Python's
        <code>ast</code> module into a fixed feedforward ReLU neural network with zero runtime control flow.
      </p>

      <section id="overview">
        <h2>Overview</h2>
        <div class="metrics">
          <div class="metric">
            <div class="metric-val">{stats['inputs']} &rarr; {stats['outputs']}</div>
            <div class="metric-label">Inputs to outputs</div>
          </div>
          <div class="metric">
            <div class="metric-val">{stats['neurons']}</div>
            <div class="metric-label">ReLU neurons ({stats['hidden_layers']} layers)</div>
          </div>
          <div class="metric">
            <div class="metric-val">{stats['copies']}</div>
            <div class="metric-label">Identity copy neurons</div>
          </div>
          <div class="metric">
            <div class="metric-val">{stats['nonzero_parameters']:,}</div>
            <div class="metric-label">Nonzero weights &amp; biases</div>
          </div>
        </div>
        {_render_pipeline_svg(stats)}
        <p>
          Every value tracked by <code>reluc</code> is a pair <code>(expr, [lo, hi])</code>: a linear combination
          of earlier nodes plus a statically proven integer interval. Knowing <code>[lo, hi]</code> lets the
          compiler choose exact big-M constants for conditionals automatically and collapse boundary equality
          checks (such as <code>board[i] == 0</code> or <code>board[i] == 2</code>) from 3 neurons down to 1.
          Identical ReLU expressions are deduplicated by <code>Builder</code>, so dynamic reads and writes share
          one set of <code>move == k</code> indicator neurons.
        </p>
      </section>

      <section id="subset">
        <h2>Supported Python subset</h2>
        <p>
          Any pure Python function written in this subset runs directly in Python as a reference oracle and
          compiles to an exact ReLU network via <code>reluc.compile_fn</code>.
        </p>
        <table>
          <thead>
            <tr><th>Construct</th><th>Syntax</th><th>Compilation behaviour</th></tr>
          </thead>
          <tbody>
            {subset_rows}
          </tbody>
        </table>
      </section>

      <section id="gates">
        <h2>Operator &amp; gate lowering</h2>
        <p>
          Exact ReLU formulas implemented in <code>src/reluc/gates.py</code>. All operands are integers;
          bits take values in <code>{{0, 1}}</code>.
        </p>
        <table>
          <thead>
            <tr>
              <th>Operator / pattern</th>
              <th>Category</th>
              <th>ReLU lowering</th>
              <th class="num">Neurons</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {gate_rows}
          </tbody>
        </table>
      </section>

      <section id="io">
        <h2>Input &amp; output mapping</h2>
        <p>
          Input bounds are declared when calling <code>compile_fn</code>; output bounds are inferred
          automatically by interval propagation through the AST.
        </p>
        <div class="two-col">
          <div>
            <h3>Inputs ({stats['inputs']} nodes)</h3>
            <table>
              <thead>
                <tr><th>Parameter</th><th>Shape</th><th class="num">Range</th><th>Input nodes</th></tr>
              </thead>
              <tbody>
                {"".join(in_rows)}
              </tbody>
            </table>
          </div>
          <div>
            <h3>Outputs ({stats['outputs']} nodes)</h3>
            <table>
              <thead>
                <tr><th>Return key</th><th>Shape</th><th class="num">Range</th><th>Output nodes</th></tr>
              </thead>
              <tbody>
                {"".join(out_rows)}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section id="statements">
        <h2>Source-to-neuron mapping</h2>
        <p>
          Each top-level statement in <code>tictactoe.rules.step</code> and the new (non-reused) ReLU neurons
          it emits. Notice how <code>o_won_before</code> emits only 9 neurons because <code>Builder</code>
          reuses the <code>board[i] - 1</code> neurons already created by <code>x_won_before</code>.
        </p>
        <table>
          <thead>
            <tr>
              <th class="num">Lines</th>
              <th>AST node</th>
              <th>Python statement</th>
              <th class="num">Depth</th>
              <th>Emitted neurons</th>
            </tr>
          </thead>
          <tbody>
            {"".join(stmt_rows)}
          </tbody>
        </table>
      </section>

      <section id="ast">
        <h2>Parsed AST of <code>tictactoe.rules.step</code></h2>
        <p>
          Live output of <code>ast.parse</code> on the compiled source function (with <code>ctx</code>
          load/store markers omitted for readability).
        </p>
        <div class="ast-controls">
          <button type="button" id="ast-expand">Expand all</button>
          <button type="button" id="ast-collapse">Collapse to depth 2</button>
          <input type="search" id="ast-search" placeholder="Filter AST nodes (e.g. Compare, If)">
        </div>
        <div class="ast-tree" id="ast-root">
          {ast_html}
        </div>
      </section>

      <section id="layers">
        <h2>Layer-by-layer network structure</h2>
        <p>
          <code>reluc.net.Network</code> packs neurons by DAG depth into dense <code>relu(W x + b)</code>
          layers. Earlier values still read by a deeper layer are forwarded by identity copy neurons
          <code>relu(1 * x) = x</code> (exact because inputs and ReLU outputs are non-negative).
        </p>
        <div class="legend">
          <span><span class="swatch" style="background:var(--fresh)"></span>Fresh neurons</span>
          <span><span class="swatch" style="background:var(--copy)"></span>Copy neurons</span>
        </div>
        <table>
          <thead>
            <tr>
              <th class="num">Layer</th>
              <th class="num">Fresh</th>
              <th class="num">Copies</th>
              <th class="num">Weight matrix</th>
              <th class="num">Nonzeros</th>
              <th>Width breakdown</th>
            </tr>
          </thead>
          <tbody>
            {"".join(layer_rows)}
          </tbody>
        </table>
      </section>

      <section id="trace">
        <h2>Worked trace examples</h2>
        <p>
          Two real forward passes evaluated through <code>compiled.network.trace(...)</code>:
          <strong>Example A</strong> is a legal opening move (X plays center square 4 on an empty board:
          {ex1_active}/{stats['neurons']} neurons active);
          <strong>Example B</strong> is an illegal repeat move (O attempts the already-occupied square 4:
          {ex2_active}/{stats['neurons']} neurons active, board and turn stay unchanged).
        </p>
        <table>
          <thead>
            <tr>
              <th>Named label / output</th>
              <th class="num">Example A (legal: X &rarr; 4)</th>
              <th class="num">Example B (illegal: O &rarr; 4)</th>
            </tr>
          </thead>
          <tbody>
            {trace_rows}
          </tbody>
        </table>
      </section>

      <section id="source">
        <h2>Full compiled source</h2>
        <p>Exact source inspected by <code>reluc.compile_fn</code> from <code>src/tictactoe/rules.py</code>:</p>
        <pre><code>{escape(compiled.source)}</code></pre>
      </section>
    </main>
  </div>

  <script>
    const astRoot = document.getElementById("ast-root");
    document.getElementById("ast-expand").addEventListener("click", () => {{
      astRoot.querySelectorAll("details").forEach(d => d.open = true);
    }});
    document.getElementById("ast-collapse").addEventListener("click", () => {{
      astRoot.querySelectorAll("details").forEach(d => {{
        let depth = 0, p = d.parentElement;
        while (p && p !== astRoot) {{ if (p.tagName === "DETAILS") depth++; p = p.parentElement; }}
        d.open = depth < 2;
      }});
    }});
    document.getElementById("ast-search").addEventListener("input", (e) => {{
      const q = e.target.value.trim().toLowerCase();
      astRoot.querySelectorAll(".ast-hit").forEach(el => el.classList.remove("ast-hit"));
      if (!q) return;
      astRoot.querySelectorAll(".ast-kind, .ast-lit, .ast-field").forEach(el => {{
        if (el.textContent.toLowerCase().includes(q)) {{
          el.classList.add("ast-hit");
          let p = el.parentElement;
          while (p && p !== astRoot) {{
            if (p.tagName === "DETAILS") p.open = true;
            p = p.parentElement;
          }}
        }}
      }});
    }});
  </script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Generate the live HTML reference for reluc and Tic-Tac-Toe.")
    parser.add_argument("--out", default="docs/reluc.html", help="output HTML file path (default: docs/reluc.html)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
