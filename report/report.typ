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

#figure(
  image("media/merge_neurons.svg", width: 88%),
  caption: [One merge decision as connected neurons, with every weight on its
    edge and every bias in its neuron: slot 1 merges with slot 2 when slot 2
    holds a tile, both hold the same tile, and slot 1 didn't already merge into
    slot 0. The "NOT" of `merges0` folds into the weight $-1$ and the bias.],
) <fig:merge>

In the terms of the course's neural network module, the network is a
feedforward network that is used like a recurrent one: its board and score
outputs are its next inputs. The same slide weights are used for every line of
the board, the way a convolution uses the same kernel at every position.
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

The environment is a small version of 2048 (`rules.py`, about 100 lines of
plain Python). The board is $3 times 3$. Each cell holds an exponent $e$: 0 is an
empty cell and $e >= 1$ is the tile $2^e$. An arrow key slides every tile as far
as it can go. Two equal neighbours merge into one tile of twice the value, each
tile at most once per move, and the new tile's value is added to the score.
After a move that changes the board, a 2 appears in a random empty cell. The game
is won when a 128 appears ($e = 7$) and lost when no move changes the board.

The game is fully observable, stochastic (the new tile), sequential and
discrete. Since the game ends at 128, every value in the network is a small
whole number, and FP32 stores every whole number up to $2^24$ exactly
@goldberg1991floating, so the network computes the rules exactly.

The network's inputs for one move are the 9 exponents, the score, 4 arrow bits
(exactly one is 1) and one random whole number $s in [0, 2520)$ drawn by the
host, since a network can't make random numbers. Its outputs are the next board
and score, the bits "changed", "won" and "game over", and the board before the
new 2 with its number of empty cells (for the search player).

== The network

The network (`game.py`) has five parts:

+ *Every move is a move to the left.* Instead of 4 slide circuits, the network
  reads each line in the order of the pressed arrow: moving down, line 1 is
  column 1 read from the bottom up. Each value is a sum over the 4 directions
  of `key ? cell : 0`, and only the pressed key's term isn't 0.
+ *Slide each line* to the left (@sec:slide).
+ *Write the lines back* the same way, the other way around, and compare the
  result with the old board to get the bit "changed".
+ *Spawn a 2.* The 2 goes into the $k$-th empty cell, with
  $k = floor(s n slash 2520)$ for $n$ empty cells. 2520 is the least common
  multiple of $1, dots, 9$, so every empty cell gets exactly $2520 slash n$ of the
  values of $s$: each is equally likely. The network can't multiply $s$ by $n$,
  so it counts $k$ with fixed thresholds:
  $ k = sum_(n=2)^9 sum_(m=1)^(n-1) [n_"empty" = n] and [s >= m dot 2520 slash n]. $
  Cell $c$ gets the 2 when the move changed the board, $c$ is empty, and the
  number of empty cells before $c$ equals $k$.
+ *Won and game over.* Won is "some cell $>= 7$". Game over is "no cell is
  empty and no two neighbours are equal".

== The first layer as a matrix <sec:layer1>

One move's inputs form a column vector $x_0$ of 15 numbers, and layer 1 is
$x_1 = "ReLU"(W_1 x_0 + b_1)$ with a $104 times 15$ matrix $W_1$. Grouping the
rows by part and the columns by input gives
$ x_0 = mat(bold(b); "score"; bold(k); s), quad
  W_1 = mat(P, 0, 8K, 0; 0, 0, 0, bold(1)_54; I_9, 0, 0, 0; 0, 1, 0, 0; 0, 0, I_4, 0), quad
  W_1 x_0 + b_1 = mat(P bold(b) + 8 K bold(k) - 8; s - (c_j - 1) "and" s - c_j; bold(b); "score"; bold(k)) $
where $bold(b)$ holds the 9 exponents, $bold(k)$ the 4 arrow bits, and the
row groups are 36 read neurons, 54 threshold neurons, and 14 copies.

- *Read neurons (part 1).* $P$ and $K$ are 0/1 matrices with one 1 per row: $P$
  picks the cell a neuron reads and $K$ its arrow. Each neuron is
  $"ReLU"(b_i + 8 k_d - 8)$, which is `key ? cell : 0` with $M = 8$: it is $b_i$
  when arrow $d$ is pressed, and 0 otherwise since $b_i <= 7$.
- *Threshold neurons (part 4).* Each of the 27 thresholds $c_j$ gets the pair
  $"ReLU"(s - c_j + 1)$ and $"ReLU"(s - c_j)$; layer 2 subtracts them to get
  $[s >= c_j]$.
- *Copies* pass the board, score and arrow bits on to later layers.

For example, with the top row $2 dot 2$, a 4 in the centre, the left arrow and
$s = 1000$, the input is $x_0 = (1, 0, 1, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1000)^top$.
The neuron reading line 0, slot 0 for the left arrow gives
$"ReLU"(1 + 8 - 8) = 1$, the one for the right arrow gives
$"ReLU"(1 + 0 - 8) = 0$, and the threshold pair for $c = 840$ gives $161$ and
$160$, so $[s >= 840] = 1$. Only 140 of the 1,560 entries of $W_1$ are not 0.

The search player evaluates many states at once: their vectors are the
columns of a $15 times B$ matrix $X_0$, and each layer is one matrix product
$X_L = "ReLU"(W_L X_(L-1) + b_L bold(1)^top)$. A forward pass is therefore 20
matrix products, one per layer. In @fig:gephi, the edges between two
neighbouring columns of neurons are the nonzero entries of one $W_L$.

== Sliding one line <sec:slide>

The reference `slide_line` removes the empty cells, merges equal neighbours in a
loop, and packs the result again. The network does the same three steps with
no loop. For a line $r_0, r_1, r_2$:

+ *Pack.* $"occupied"_p = [r_p >= 1]$. A tile lands in the slot numbered by how
  many tiles are before it, $"before"_p = sum_(q < p) "occupied"_q$. The bit
  $"packedFrom"_(s,p) = "occupied"_p and ["before"_p = s]$ says that the tile at
  position $p$ lands in slot $s$, and
  $"packed"_s = sum_p ("packedFrom"_(s,p) ? r_p : 0)$.
+ *Merge.* $"merges"_s = "filled"_(s+1) and ["packed"_s = "packed"_(s+1)] and
  not "merges"_(s-1)$ for $s = 0, 1$.
+ *Pack again.* Slot $s$ survives if it holds a tile that didn't merge into the
  slot before it. A surviving tile moves left by the number of merges before it,
  to $"final"_s = s - sum_(j <= s - 2) "merges"_j$. The bit
  $"lands"_(s,f) = "survives"_s and ["final"_s = f]$ places it, and
  $"result"_f = sum_s ("lands"_(s,f) ? "packed"_s + "merges"_s : 0)$.

A merge of two $2^e$ tiles scores $2^(e+1)$: the network adds
$2^(e+1) dot ("merges"_s and ["packed"_s = e])$ over every slot $s$ and every
$e = 1, dots, 7$. @fig:line follows one line through these steps, with the
values from the network.

#figure(
  image("media/line_slide.svg", width: 62%),
  caption: [One line, 2 · 2, moved left, with every value read from the
    network. Solid lines are the 1s of the bit matrices `packedFrom` and `lands`;
    dashed lines are the pairs that could be 1 for another line. A tile never
    moves right, so those pairs have no neuron.],
) <fig:line>

== The expectiminimax player

The search player (`agents.py`) looks 2 moves ahead with expectiminimax
@russell2021aima. At a MAX node it tries the 4 moves; a move that doesn't change
the board is skipped. At a CHANCE node the 2 can appear in any of the $n$ empty
cells, each with probability $1 slash n$. The player finds every outcome by
running the network, never the rules: it reads $n$ from the network's output,
then runs the network once for each $k = 0, dots, n - 1$, with
$s = k dot 2520 slash n$. All states at one level of the tree go through the
network as one batch. When the search stops, a state is worth
$100000$ if it is won, 0 if it is lost, and otherwise its score plus its number
of empty cells. A second player presses a uniformly random arrow.

== Validation

Two scripts check the network against the reference rules (`rules.py`), and
count every case that differs.

`validate.py` runs three checks:

+ *Every line*: all $8^3 = 512$ lines of exponents $0, dots, 7$, in all 4
  directions, against the reference `move` and its points.
+ *Every random number*: all 2,520 values of $s$ on 3 boards for each number of
  empty cells after the move (1 to 8), so every place a 2 can go is checked.
+ *Random states*: 100,000 random boards with random scores, arrows and
  random numbers, against everything the network outputs.

`measure.py` plays whole games through the network, 1,000 with each player, and
compares every move with the reference, given the same random numbers.

= Results

== Quantitative results

All numbers come from `validate.py` and `measure.py` (the output of
`measure.py` is `measurements.txt` in the repository), run with Python 3.13 and
NumPy on an Apple Silicon laptop.

*Exactness.* Every check of the validation passed with no difference from the
reference: 2,048 line slides, 60,480 random-number cases, 100,000 random states,
and all 112,991 moves of the 2,000 games.

*Size.* The network has 15 inputs, 23 outputs, 559 neurons in 19 ReLU layers, and
a linear output layer (@tab:size). It also has 1,934 copy neurons, which only
carry values to later layers. Of its 325,276 weights and biases, 6,877 are not 0.
One line's slide is 83 neurons over 10 layers. The 3 lines run side by side, in
the same layers.

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    table.header[*Part*][*Neurons*][*Layers*],
    [1. read the lines in the arrow's order], [36], [1],
    [2. slide the 3 lines], [249], [2–11],
    [3. write the lines back, "changed"], [64], [12–14],
    [4. spawn a 2], [145], [1–17],
    [5. won and game over], [65], [18–19],
    [*Total*], [*559*], [*19*],
  ),
  caption: [Neurons per part of the network, not counting copies. The spawn's
    threshold neurons on $s$ only read an input, so they sit in layer 1.],
) <tab:size>

*Players.* @tab:agents compares the two players over 1,000 games each (seeds 0
to 999). The expectiminimax player won 436 games (43.6%). Every game it didn't
win ended with a 64 or a 32 as the largest tile. The random player won none, and
its largest tile was 64 in 78 games. The search ran the network on 217 states
per move on average (at most 900), and 1,000 games took 147 seconds.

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
winning move, from a board we set up by hand:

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
    the neurons that feed `can_move` (right). Green neurons are not 0.],
) <fig:gephi>

= Discussion

== Limitations

- *Copy neurons.* 1,934 of the 2,493 neurons in the layers are copies, and most
  of the 325,276 weights are 0. Packing the neurons into strict layers is what
  makes the network a textbook multilayer perceptron, but it is wasteful.
- *A small game.* The board is $3 times 3$, only 2s appear, and the game ends
  when a 128 appears. A larger board means building a larger network, which
  `game.py` can do, but we didn't test it.
- *Depth.* 19 layers for one move: the slide ends at layer 11, writing the lines
  back at layer 14, the spawn at layer 17, and won and game over at layer 19.
- *The player.* The search looks only 2 moves ahead, with a simple leaf value,
  and wins 43.6% of games. It was built to use the network, not to play well.
- *Randomness.* The network can't make random numbers. It depends on the host
  for them.

== Future work

- Residual connections, as in ResNets and transformers, would carry values
  forward without copy neurons.
- Write the slide as a RASP program, compile it with Tracr, and compare the
  size, depth and exactness of the two networks.
- Learn part of the player: let the network compute features (empty cells,
  possible merges, largest tile) and learn only a final linear layer with
  Q-learning, as with the factored Q-functions of the course's reinforcement
  learning module.
- A deeper search, or a better leaf value, and a larger board.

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
