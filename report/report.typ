#import "@preview/ilm:2.1.1": *
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set text(lang: "en")

// Marks something the team still has to fill in. Remove every use before submitting.
#let todo(body) = text(fill: red)[*[TODO: #body]*]

#show: ilm.with(
  title: [COMP 3106 A \ Final Project Report],
  // TODO: student numbers.
  authors: ("Ryushen Tan, TODO student number", "James Yap, TODO student number", "Ryan Zhang, TODO student number"),
  date: datetime(year: 2026, month: 12, day: 11),
  abstract: [
    A small version of the game 2048 whose rules are computed by a neural
    network with hand-picked weights, and an expectiminimax player that uses
    that network as its model of the game. Code:
    #link("https://github.com/james-yap/twilight-2048")[github.com/james-yap/twilight-2048].
  ],
  // Placed by hand at the end, since ilm sets it at 0.85em, below the 10pt minimum.
  bibliography: none,
  table-of-contents: none,
  paper-size: "us-letter",
  chapter-pagebreak: false,
)

// The course allows 10pt and up. ilm sets 12pt.
#set text(size: 11pt)
// ilm lets tables break across pages. Keep each figure whole.
#show figure: set block(breakable: false)

= Statement of contributions

#todo[Say whether each member made a significant contribution and whether the
contributions were about equal, and list what each member worked on.]

= Introduction

== Background and motivation

A neural network is usually trained. An architecture is selected, and gradient
descent picks the weights so that the network approximates some target function.
A network can also be built by hand. A single neuron
$y = "ReLU"(w dot x + b)$, with $"ReLU"(z) = max(0, z)$, acts as a logic gate if
we choose $w$ and $b$ ourselves. For example, $"ReLU"(a + b - 1)$ is the AND of
two bits $a$ and $b$. 

Refer to Exercises 1 and 2 of the neural network module: 
a single neuron for NAND and NOR, with weights picked by
hand. Gates like these can be combined into any Boolean function
@mcculloch1943logical.

This project takes that exercise further. We build the complete rules of a game
from neurons whose weights we picked, with no training.

== Objectives

+ Write the rules of a small version of the game 2048 as a neural network of
  ReLU neurons with hand-picked weights. The network has only ordinary layers,
  $x_"next" = "ReLU"(W x + b)$, and no `if` or loop. Every move runs the same
  network once.
+ After every move, its board, score and status must be
  equal to an ordinary implementation of the rules. (exactness)
+ Every neuron has a name and a meaning, and a reader
  can check its weights by hand. (explanability)
+ An expectiminimax player that uses the network, and
  nothing else, to see what a move does. (search algorithm)

Building a strong player was not an objective.

== Related work

McCulloch and Pitts showed that threshold neurons can
compute logic functions @mcculloch1943logical. Minsky and Papert showed that a
single-layer perceptron can't compute XOR @minsky1969perceptrons, which is why
some of our gates need a hidden layer. Recurrent networks with rational weights
can simulate a Turing machine @siegelmann1995computational, and transformers
with hard attention are Turing complete as well @perez2021attention. These
results show that _some_ network exists for a computation. We build one specific
network by hand and check it.

RASP @weiss2021thinking is a small
programming language whose operations match what one transformer layer can do:
elementwise maps, `select` (an attention pattern), `aggregate` (read through that
pattern) and `selector_width` (count the selected positions). Tracr
@lindner2023tracr compiles RASP programs into the weights of a real transformer,
to give interpretability research models whose correct explanation is known.
Our slide uses the same patterns: counting the tiles before a position is a
`selector_width`, and moving each tile to its slot is a hard `select` followed by
an `aggregate` (@sec:slide).

Most AI work on 2048 is about playing it well, e.g. with
temporal difference learning of n-tuple networks @szubert2014temporal, or with
expectimax search @russell2021aima. Here the network does not choose moves. It
_is_ the game, and a search player is built on top of it.

Earlier, we experimented with using handwired @chenglou2026handwired as a 
convenience framework, but eventually decided to build ours from scratch in
Python, with a much smaller set of building blocks.

== Novelty

Tracr and RASP already turn hand-written programs into exact network weights
without training, so building a network by hand is not new in itself. What is
different here:

- The network is a plain multilayer perceptron of ReLU layers, not a transformer,
  and every value is exact. Tracr's compiled attention only approximates hard
  attention with a large softmax scale.
- The network keeps state. Its output (board and score) is fed back as its next
  input on every move, so it runs like a Recurrent Neural Network (RNN), while
  each move is a feedforward pass (@fig:loop). Randomness comes in through an
  input.
- A search player uses the network as its model, and we check the network
  against a reference implementation on every line, on 100,000 random states and
  over 2,000 complete games.

#figure(
  diagram(
    spacing: (2.2em, 1.2em),
    node-stroke: 0.6pt,
    node-corner-radius: 3pt,
    node((0, 0), [board, score], name: <state>),
    node((0, 1), [arrow key], name: <key>),
    node((0, 2), [random number], name: <rand>),
    node((1, 1), align(center)[network \ (one feedforward pass)], name: <net>, inset: 8pt),
    node((2, 0), [next board, next score], name: <next>),
    node((2, 2), [changed, won, game over], name: <bits>),
    edge(<state>, <net>, "-|>"),
    edge(<key>, <net>, "-|>"),
    edge(<rand>, <net>, "-|>"),
    edge(<net>, <next>, "-|>"),
    edge(<net>, <bits>, "-|>"),
    edge(<next>, <state>, "-|>", bend: -35deg, dash: "dashed",
      label: [becomes the input on the next key press], label-side: right),
  ),
  caption: [One move is one feedforward pass. The next board and score are fed
    back as the next move's input, which makes the network recurrent (RNN).],
) <fig:loop>

= Methods

We do not write the network's weight matrices by hand. Instead, we build the
game's rules one named neuron at a time using a small Python library (`net.py`),
the way a programmer wires logic gates into a circuit. Every neuron computes
$"ReLU"(w dot x + b)$ from inputs or earlier neurons, with $w$ and $b$ chosen by
us.

Because a standard multilayer perceptron only lets each layer read the layer
right before it, `net.py` packs this graph of neurons into layers. Inputs sit at
layer 0, and every neuron goes one layer after the latest value it depends on: a
neuron reading only inputs sits in layer 1, one reading a layer-1 neuron sits in
layer 2, and so on. If a neuron in layer 3 still needs an input from layer 0,
`net.py` carries that value through layers 1 and 2 using _copy_ neurons,
$"ReLU"(1 dot x) = x$. Copying is exact because every value in the network is at
least 0: the inputs are non-negative, and every neuron is a ReLU.

Packing all neurons into layers gives a standard feedforward network of depth $D$:
$ x_L = "ReLU"(W_L x_(L-1) + b_L), quad L = 1, dots, D, quad "out" = W_"out" x_D + b_"out" $
with $x_0$ the inputs. The depth $D$ is not chosen in advance; it is simply the
number of sequential steps the finished circuit needs. For our $3 times 3$ game,
wiring all five parts of the rules together gives $D = 19$ ReLU layers (broken
down in @tab:size).

This is to simplify the network to follow standard multilayer perceptron style.
We could've also used skip connections or residual streams (see @future-work).

@tab:gates lists the building blocks (`gates.py`). A bit is a value that is
exactly 0 or 1. Every other value is a small whole number. An `if` becomes
arithmetic: `bit ? x : 0` is $"ReLU"(x - M(1 - "bit"))$ for $0 <= x <= M$. When
the bit is 1 this is $x$, and when it is 0 the argument is at most 0. So the
network needs no multiplication of two values.

#figure(
  table(
    columns: 3,
    align: (left, left, right),
    table.header[*Meaning*][*Neurons*][*Count*],
    [`!a`], [$1 - a$], [0],
    [`a && b && ...` ($n$ bits)], [$"ReLU"(a + b + dots - (n - 1))$], [1],
    [`a || b || ...`], [$1 - "ReLU"(1 - a - b - dots)$], [1],
    [`x >= 1` ($x >= 0$)], [$x - "ReLU"(x - 1)$], [1],
    [`x >= c`], [$"ReLU"(x - c + 1) - "ReLU"(x - c)$], [2],
    [`x == y`, with $d = x - y$], [$"ReLU"(d + 1) - 2 "ReLU"(d) + "ReLU"(d - 1)$], [3],
    [`bit ? x : 0`, $0 <= x <= M$], [$"ReLU"(x - M(1 - "bit"))$], [1],
  ),
  caption: [Building blocks. $a, b$ are bits and $x, y, c$ are whole numbers.
    "Count" is the number of ReLU neurons.],
) <tab:gates>

The test `x == y` is a "hat": it is 1 at $d = 0$ and 0 at every other whole
number $d$.

Convolutional neural networks share the same kernel at every position.
Our network is instead a recurrent neural network, meaning the same feedforward
pass is shared between every turn the player makes a move. @tab:io shows which
inputs and outputs form the loop: the board and score are the state, fed back
on every move, while the other inputs are new each move and the other outputs
are only read by the host.

#figure(
  table(
    columns: 4,
    align: (left, left, left, left),
    table.header[][*State (fed back)*][*New each move*][*Read by the host*],
    [*Inputs (15)*], [9 exponents, score], [4 arrow bits, random number $s$], [],
    [*Outputs*], [next 9 exponents, next score], [], [changed, won, game over;
      board before the new 2 and its number of empty cells],
  ),
  caption: [The network's inputs and outputs for one move. The state has the
    same 10 numbers going in and coming out, which makes the network recurrent.],
) <tab:io>

== Task environment

The environment is a small version of 2048.
The board is shrunk down to $3 times 3$ for simplicity. 
Each cell holds an exponent $e$: 0 is an
empty cell and $e >= 1$ is the tile $2^e$. An arrow key slides every tile as far
as it can go. Two equal neighbours merge into one tile of twice the value, each
tile at most once per move, and the new tile's value is added to the score.
After a move that changes the board, a 2 appears in a random empty cell. The game
is won when a 128 appears ($e = 7$) and lost when no move changes the board.

The game is fully observable, stochastic (the new tile that randomly spawns in
on every turn), sequential and
discrete. Since the game ends at 128, every value in the network is a small
whole number, and FP32 stores every whole number up to $2^24$ exactly
@goldberg1991floating, so the network computes the rules exactly.

The network's inputs for one move are the 9 exponents (3x3 grid), the score, 4 arrow bits
(exactly one is 1) and one random whole number $s in [0, 2520)$ drawn by the
host, since a network can't make random numbers. Its outputs are the next board
and score, the bits "changed", "won" and "game over", and the board before the
new 2 with its number of empty cells (for the search player).

== The network

The network (`game.py`) computes one move in five stages:

+ Instead of building four separate slide networks (one for each direction), the
  network first rearranges the $3 times 3$ board into three lines of three cells
  oriented along the chosen move direction, so that every move becomes a slide
  to the left. For a left move, the three lines are the three rows read from
  left to right; for a down move, the three lines are the three columns read
  from the bottom up (so the bottom cell comes first). To read the cell at a
  given position in a line, the network computes `key ? cell : 0` for each of
  the four arrow-key input bits and adds the four results together. Because
  exactly one arrow-key bit is 1, only the cell for the chosen direction
  survives and the other three terms are 0.
+ The network slides each of the three lines to the left using the same weights
  for every line (@sec:slide).
+ Next, the network maps the three slid lines back onto the $3 times 3$ grid,
  reversing the direction mapping from step 1 (again summing `key ? tile : 0`
  over the four arrow-key bits for each cell). Comparing every cell on the slid
  board with its value before the move gives the `changed` bit: 1 if at least
  one cell changed, and 0 otherwise.
+ If the move changed the board, a new 2 appears in the $k$-th empty cell
  (counting from 0 in row-major order), where $k = floor(s n slash 2520)$ for
  $n$ empty cells after the slide and random input $s in [0, 2520)$. We use 2520
  because it is the least common multiple of $1, dots, 9$: for any empty-cell
  count $n$ from 1 to 9, dividing $[0, 2520)$ into $n$ equal intervals assigns
  exactly $2520 slash n$ values of $s$ to each empty cell, so every empty cell
  is equally likely. Because the network cannot multiply $s$ by $n$, it computes
  $k$ by counting how many thresholds $m dot 2520 slash n$ the random input $s$
  reaches (writing $[P]$ for 1 when condition $P$ holds and 0 otherwise):
  $ k = sum_(n=2)^9 sum_(m=1)^(n-1) [n_"empty" = n] and [s >= m dot 2520 slash n]. $
  A cell $c$ receives the new 2 (adding 1 to its exponent) when three bits are
  all 1: the move changed the board, cell $c$ is empty, and the number of empty
  cells before $c$ equals $k$.
+ Finally, after the new 2 is placed, the network checks whether the game has
  ended. The `won` bit is 1 if any cell has exponent at least 7 (tile 128). The
  `game over` bit is 1 if no cell is empty and no two orthogonally adjacent
  cells hold equal tiles, meaning no move could change the board.

== The first layer as a matrix <sec:layer1>

One move's inputs form a column vector $x_0$ of 15 numbers, and layer 1 is
$x_1 = "ReLU"(W_1 x_0 + b_1)$ with a $104 times 15$ matrix $W_1$. Grouping the
rows by role and the columns by input gives
$ x_0 = mat(bold(b); "score"; bold(k); s), quad
  W_1 = mat(P, 0, 8K, 0; 0, 0, 0, bold(1)_54; I_9, 0, 0, 0; 0, 1, 0, 0; 0, 0, I_4, 0), quad
  W_1 x_0 + b_1 = mat(P bold(b) + 8 K bold(k) - 8; s - (c_j - 1) "and" s - c_j; bold(b); "score"; bold(k)) $
where $bold(b)$ holds the 9 cell exponents and $bold(k)$ holds the 4 arrow-key
bits. The 104 rows of layer 1 split into three groups:

- The first 36 rows are read neurons for stage 1 (9 cells across 4 directions).
  Here $P$ ($36 times 9$) and $K$ ($36 times 4$) are 0/1 matrices with a single
  1 per row: $P$ picks which cell a neuron reads and $K$ picks which arrow-key
  bit gates it. Each neuron computes $"ReLU"(b_i + 8 k_d - 8)$, which is
  `key ? cell : 0` with $M = 8$: it outputs $b_i$ when arrow key $d$ is chosen,
  and 0 otherwise since $b_i <= 7$.
- The next 54 rows are threshold neurons for stage 4. Across $n = 2, dots, 9$
  and $m = 1, dots, n - 1$, many fractions $m slash n$ simplify to the same
  value (such as $1 slash 2 = 2 slash 4 = 3 slash 6 = 4 slash 8$), leaving 27
  distinct thresholds $c_j = m dot 2520 slash n$. Each threshold uses two
  neurons, $"ReLU"(s - c_j + 1)$ and $"ReLU"(s - c_j)$, which layer 2 subtracts
  to get $[s >= c_j]$.
- The last 14 rows are copy neurons that carry the board, score, and arrow-key
  bits forward to later layers.

For example, suppose the top row is 2, empty, 2 (exponents 1, 0, 1), the centre
cell is 4 (exponent 2), the left arrow key is chosen, and $s = 1000$. The input
vector is $x_0 = (1, 0, 1, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1000)^top$. The
neuron reading line 0, position 0 for the left direction outputs
$"ReLU"(1 + 8 - 8) = 1$, while the one for the right direction outputs
$"ReLU"(1 + 0 - 8) = 0$. The threshold pair for $c = 840$ outputs $161$ and
$160$, whose difference in layer 2 gives $[s >= 840] = 1$. Only 140 of the 1,560
entries of $W_1$ are nonzero.

The search player evaluates many states at once by stacking their input vectors
as the columns of a $15 times B$ matrix $X_0$, so each layer becomes one matrix
product $X_L = "ReLU"(W_L X_(L-1) + b_L bold(1)^top)$. A forward pass is
therefore 20 matrix products: 19 ReLU layers plus the final linear output layer.
In @fig:gephi, each column is one layer of non-copy neurons, and each edge is a
nonzero weight from a neuron to another neuron that reads it.

== Sliding one line <sec:slide>

The reference function `slide_line` removes empty cells, merges equal neighbours
in a loop, and packs the result again. The network performs the same three steps
without a loop on a line of three exponents $r_0, r_1, r_2$:

+ First, the network packs non-empty tiles to the left. Let
  $"occupied"_p = [r_p >= 1]$ be 1 if position $p$ holds a tile. Each tile lands
  in the slot equal to the number of tiles before it,
  $"before"_p = sum_(q < p) "occupied"_q$. The bit
  $"packedFrom"_(s,p) = "occupied"_p and ["before"_p = s]$ is 1 when the tile at
  position $p$ moves into slot $s$, giving
  $"packed"_s = sum_p ("packedFrom"_(s,p) ? r_p : 0)$ and
  $"filled"_s = ["packed"_s >= 1]$.
+ Second, the network checks for merges between adjacent packed slots. Slot $s$
  merges with slot $s + 1$ when both hold the same non-empty tile and slot $s$
  did not already merge into slot $s - 1$:
  $"merges"_0 = "filled"_1 and ["packed"_0 = "packed"_1]$ and
  $"merges"_1 = "filled"_2 and ["packed"_1 = "packed"_2] and not "merges"_0$
  (with $"merges"_2 = 0$).
+ Third, the network packs the line again after merging. Slot $s$ survives if it
  holds a tile that was not absorbed into slot $s - 1$, i.e.
  $"survives"_0 = "filled"_0$ and
  $"survives"_s = "filled"_s and not "merges"_(s-1)$ for $s = 1, 2$. A surviving
  tile shifts left by the number of merges before it, to
  $"final"_s = s - sum_(j <= s - 2) "merges"_j$. The bit
  $"lands"_(s,f) = "survives"_s and ["final"_s = f]$ places it in output slot
  $f$, and $"result"_f = sum_s ("lands"_(s,f) ? "packed"_s + "merges"_s : 0)$.
  Adding $"merges"_s$ increases a merged tile's exponent by 1, which doubles its
  value.

A merge of two $2^e$ tiles scores $2^(e+1)$ points, so the network adds
$2^(e+1) dot ("merges"_s and ["packed"_s = e])$ over $s in {0, 1}$ and
$e = 1, dots, 7$. @fig:line traces one line through these three steps using
values read directly from the network.

#figure(
  image("media/line_slide.svg", width: 62%),
  caption: [One line, 2 · 2 (where · is an empty cell), moved left, with every
    value read from the network. Solid lines are the 1s of the bit matrices
    `packedFrom` and `lands`; dashed lines are the pairs that could be 1 for
    another line. A tile never moves right, so those pairs have no neuron.],
) <fig:line>

== The expectiminimax player

The search player (`agents.py`) looks 2 player moves ahead (move, spawn, move,
spawn) with expectiminimax @russell2021aima. At a MAX node it tries the four
arrow directions and skips any move that leaves the board unchanged. At a CHANCE
node the new 2 can appear in any of the $n$ empty cells, each with probability
$1 slash n$. The player finds every outcome by querying the network rather than
the reference rules: it reads $n$ from the network's output, then runs the
network once for each $k = 0, dots, n - 1$ with $s = k dot 2520 slash n$. All
states at one depth of the tree are evaluated together as a single batch. At the
search leaves, a won state is worth 100,000, a lost state is worth 0, and any
other state is worth its score plus its number of empty cells. As a baseline, a
second player chooses one of the four arrow directions uniformly at random on
each turn.

== Validation

Two scripts compare the network against the reference rules (`rules.py`) and
count any case where their outputs differ.

The script `validate.py` runs three checks:

+ All $8^3 = 512$ possible lines of exponents $0, dots, 7$ in all four move
  directions (2,048 slides in total), compared against the reference `move`
  and its points.
+ All 2,520 values of the random input $s$ on 3 boards for each post-move
  empty-cell count from 1 to 8 (60,480 cases in total), checking every place
  a 2 can appear.
+ 100,000 random states (random boards, scores, arrow directions, and values of
  $s$), compared against every output of the network.

The script `measure.py` plays 2,000 complete games through the network (1,000
with each player) and compares every move against the reference rules using the
same random numbers.

= Results

== Quantitative results

All measurements come from `validate.py` and `measure.py` (saved in
`measurements.txt` in the repository), run with Python 3.13 and NumPy on an
Apple Silicon laptop.

Every validation check matched the reference rules with zero differences: all
2,048 line slides, all 60,480 random-number cases, all 100,000 random states,
and all 112,991 moves across the 2,000 complete games.

The compiled network has 15 inputs, 23 outputs, 559 non-copy neurons across 19
ReLU layers, and one linear output layer (@tab:size). Packing those neurons into
strict layers adds 1,934 copy neurons, which only carry values forward. Of its
325,276 weights and biases, only 6,877 are nonzero. Sliding a single line uses
83 neurons across 10 layers, and all three lines are slid in parallel in layers
2 to 11.

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    table.header[*Stage*][*Neurons*][*Layers*],
    [1. read the three lines for the chosen direction], [36], [1],
    [2. slide the three lines], [249], [2–11],
    [3. write the lines back and compute `changed`], [64], [12–14],
    [4. spawn a 2], [145], [1–17],
    [5. check `won` and `game over`], [65], [18–19],
    [*Total*], [*559*], [*19*],
  ),
  caption: [Non-copy neurons per stage of the network. The threshold neurons
    that compare the random input $s$ against constants only read an input, so
    they sit in layer 1.],
) <tab:size>

@tab:agents compares the two players over 1,000 games each (seeds 0 to 999). The
expectiminimax player won 436 games (43.6%), and every game it did not win ended
with a 64 or a 32 as its largest tile. The random player won no games, reaching
64 in 78 games. On average, the search player evaluated 217 states per move (at
most 900), and its 1,000 games took 147 seconds.

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    table.header[][*Random*][*Expectiminimax*],
    [Games won], [0], [436],
    [Median score], [188], [600],
    [Mean score], [184.9], [641.4],
    [Mean moves per game], [43.0], [70.0],
    [Largest tile 8 / 16 / 32], [44 / 345 / 533], [0 / 0 / 70],
    [Largest tile 64 / 128], [78 / 0], [494 / 436],
    [Moves that differ from `rules.py`], [0], [0],
  ),
  caption: [1,000 games per player.],
) <tab:agents>

== Qualitative results

The game runs in the terminal (`uv run play`). Under the board, a
panel shows what the network computed for the last move. For example, for a
winning move from a board set up by hand:

```
Last move: left. Each row is read from the left.
                 read       packed  merges       result  points
row 0      64  64   ·   64  64   ·  0+1     128   ·   ·     128
row 1       2   4   2    2   4   2            2   4   2       0
row 2       4   2   4    4   2   4            4   2   4       0

New 2 in empty cell k = 0 of 2 (slot 482): row 0, column 1.
```

Each line is shown in the order the network reads it, so every move looks like
a move to the left. Every value in the panel is read from a neuron (or a
weighted sum of neurons) by name; nothing is recomputed outside the network.
@fig:line is drawn from the network in the same way.

The whole network can also be viewed while playing (`uv run play --gephi`).
Each neuron is drawn as a node in the graph tool Gephi, one column per layer,
and after every move the nodes that fired are coloured green
(@fig:gephi). Zooming in on one neuron shows which neurons feed it.

#figure(
  grid(
    columns: 2,
    gutter: 6pt,
    image("media/gephi_overview.png"),
    image("media/gephi_zoom.png"),
  ),
  caption: [The network in Gephi after one move: the whole network (left) and
    the neurons that feed `can_move` (right). Green neurons have nonzero
    outputs.],
) <fig:gephi>

= Discussion

== Limitations

- Packing the neurons into strict layers keeps the network a textbook multilayer
  perceptron, but it is wasteful: 1,934 of the 2,493 neurons in the layers are
  copies, and most of the 325,276 weights are 0.
- The game itself is simplified: the board is $3 times 3$, only 2s spawn, and
  the game ends at 128. Although `game.py` can build a larger network for a
  larger board, we did not test it.
- One move takes 19 ReLU layers: reading and sliding the lines takes layers 1 to
  11, writing them back takes layers 12 to 14, spawning a 2 finishes at layer
  17, and checking win and game over finishes at layer 19.
- The expectiminimax player only looks 2 moves ahead with a simple leaf
  evaluation function, winning 43.6% of games; it was built to exercise the
  network, not to play strongly.
- Because a deterministic feedforward network cannot generate randomness, it
  depends on the host to supply the random number $s$ on each turn.

== Future work <future-work>

- Residual connections, as in ResNets and transformers, would carry values
  forward without copy neurons.
- Writing the slide as a RASP program and compiling it with Tracr would let us
  compare the size, depth, and exactness of both networks.
- The network could compute hand-wired board features (empty cells, possible
  merges, largest tile) and learn only a final linear layer with Q-learning, as
  with the factored Q-functions of the course's reinforcement learning module.
- Extending the search player with a deeper lookahead or a better leaf
  evaluation function, and scaling the network to a standard $4 times 4$ board.

== Implications

A complete game with randomness and state can be written as an ordinary ReLU
network with hand-picked weights, and checked to be exact. A search player can
use such a network as its model without ever seeing the rules. Since every neuron
has a name and a meaning, the network can be read like a program, which is what
interpretability research tries to do for trained networks.

= Conclusion

All four objectives were met. The rules are an ordinary network of 559 ReLU
neurons in 19 layers, with every weight picked by hand (objective 1). It agreed
with the reference rules on every check: every line in every direction, 100,000
random states, every random number, and every move of 2,000 games (objective 2).
Every neuron is named, and the terminal game and the figures show the values
inside it (objective 3). The expectiminimax player uses only the network and
wins 43.6% of games, against 0% for a random player (objective 4).

= Implementation

The code is on GitHub at
#link("https://github.com/james-yap/twilight-2048")[github.com/james-yap/twilight-2048].
`README.md` explains how to play (`uv run play`), validate (`uv run validate`)
and measure (`uv run measure`). The code is in `src/game2048/`.

#bibliography("refs.bib", title: "References")
