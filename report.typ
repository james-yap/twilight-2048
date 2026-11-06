#import "@preview/ilm:2.1.1": *

#set text(lang: "en")

// Marks something the team still has to fill in. Remove every use before submitting.
#let todo(body) = text(fill: red)[*[TODO: #body]*]

#show: ilm.with(
  title: [COMP 3106 A \ Final Project Report],
  // TODO: student numbers.
  authors: ("Ryushen Tan, TODO student number", "James Yap, TODO student number", "Ryan Zhang, TODO student number"),
  date: datetime(year: 2026, month: 12, day: 11),
  abstract: [
    The game 2048, written as one hand-wired neural network with no branches
    at runtime. Code:
    #link("https://github.com/james-yap/handwired/tree/main/game2048")[github.com/james-yap/handwired], folder `game2048/`.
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
contributions were about equal, and list what each member worked on. The
proposal's schedule assigned the building blocks, the slide circuit and the page
to RT, the reference rules, the test harness, the spawn, score and status
circuits and the measurements to JY, and the agents and diagrams to RZ.]

= Introduction

== Background and motivation

A neural network is usually trained: we pick an architecture, and gradient
descent picks the weights so that the network approximates some target function.
A network can also be built by hand. A single neuron
$y = "ReLU"(w dot x + b)$ with $"ReLU"(z) = max(0, z)$ can act as a logic gate
if we choose $w$ and $b$ ourselves, e.g. $"ReLU"(a + b - 1)$ is the AND of two
bits $a$ and $b$. Gates like this can be combined into any Boolean function
@mcculloch1943logical.

The library handwired @chenglou2026handwired is built on this idea. Builder
code, written in TypeScript, runs once and appends neurons to a _circuit_. The
library then compiles the circuit into one fixed list of operations: weighted
sums, products and ReLUs over 32-bit floats (FP32). It runs this list on the CPU
in JavaScript, or on the GPU through WebGPU. The program that runs has no `if`
and no loop: every input runs exactly the same operations.

== Objectives

The objective of the project was to write the rules of the game 2048 as such a
network, so that every key press runs the same fixed list of operations no
matter what is on the board, and to check that the network plays exactly the
same game as an ordinary JavaScript version of the rules. In more detail:

+ Express every rule of the game (sliding, merging, spawning a new tile, the
  score, winning and losing) with hand-picked weights only. Control flow such as
  `if` and `for` is only allowed in the builder code that creates the network,
  and in the host code that reads keys and draws the board, which never looks at
  the rules.
+ Make the network exact, not approximately right: after every key press, its
  board and score must be equal to the reference rules.
+ Measure how big the network is (operations, weights, depth).
+ Show the network's inner values, so that a reader can follow a row sliding
  inside the network (the inspector panel).

We did not try to build a strong 2048 player.

== Related work

*Neurons as logic.* McCulloch and Pitts showed that threshold neurons can
compute logic functions @mcculloch1943logical. Minsky and Papert showed that a
single-layer perceptron can't compute XOR @minsky1969perceptrons, which is why
our XOR-like gates need a hidden ReLU. Recurrent networks with rational weights
can simulate a Turing machine @siegelmann1995computational, and transformers
with hard attention are Turing complete as well @perez2021attention. These
results show that _some_ network exists for a computation. We build one
specific network by hand and check it.

*Programs compiled into transformers.* RASP @weiss2021thinking is a small
programming language whose operations match what one transformer layer can do:
elementwise maps, `select` (an attention pattern), `aggregate` (read through that
pattern) and `selector_width` (count the selected positions). Tracr
@lindner2023tracr compiles RASP programs into the weights of a real transformer,
to give interpretability research models whose correct explanation is known.
Our slide circuit uses the same patterns: `tilesBefore` is a count like
`selector_width`, and the matrix `packedFrom` together with the sum that reads
through it is a hard `select` and `aggregate` (@sec:slide).

*2048 and AI.* Most AI work on 2048 is about playing it well, e.g. with
temporal difference learning of n-tuple networks @szubert2014temporal, or with
expectimax search @russell2021aima. Our network does not choose moves. It _is_
the game: the environment that a player would act in.

*handwired.* The library's own examples are user interface widgets and an
experimental compiler from a subset of TypeScript to circuits. None of them is a
game with randomness.

== Novelty

Tracr and RASP already turn hand-written programs into exact network weights
without training, so building a network by hand is not new in itself. What is
different here:

- The target is a plain feedforward network of weighted sums, products and
  ReLUs, not a transformer, and every value is exact. Tracr's compiled attention
  only approximates hard attention with a large softmax scale.
- The network keeps state: its output (board, score, best score) is fed back as
  its next input on every key press, and randomness comes in through input cells.
- We check exactness by comparing with a reference implementation on every row
  that can occur and over many complete games.

= Methods

== The AI method: a hand-designed network

The method is a hand-designed neural network. No weight is learned. Every
operation in the network is one of:

- an *affine* operation: $sum_i w_i x_i + b$, i.e. a weighted sum with a bias;
- a *ReGLU* @shazeer2020glu: $(sum_i u_i x_i + c) dot "ReLU"(sum_i w_i x_i + b)$,
  i.e. a ReLU neuron multiplied by a second weighted sum. With the second sum
  equal to the constant 1 it is a plain ReLU neuron;
- a *product* of two values, used to gate a value by a bit;
- a *table read* of a constant table at a whole-number index, used only to look
  up $2^(e + 1)$ for the score.

@tab:gates lists the gates we build from these. $a, b, c$ are bits and $x, y$
are whole numbers. The network's comparisons come from handwired's
`emitCompare`, which needs about 2 operations when both sides are declared to be
whole numbers, and about 15 otherwise. The two comparison rows of the table
show one way to write them, for the idea.

#figure(
  table(
    columns: 2,
    align: left,
    table.header[*JavaScript*][*Hand-wired neurons*],
    [`!a`], [$1 - a$],
    [`a && b`], [$"ReLU"(a + b - 1)$],
    [`a || b`], [$1 - "ReLU"(1 - a - b)$],
    [`x >= y`], [$"ReLU"(x - y + 1) - "ReLU"(x - y)$],
    [`x === y`], [$"ReLU"(1 - "ReLU"(x - y) - "ReLU"(y - x))$],
    [`c ? x : 0`], [$x dot "ReLU"(c)$ (one ReGLU)],
  ),
  caption: [Building blocks.],
) <tab:gates>

An `if` becomes
arithmetic: `bit ? x : y` is computed as $"bit" dot x + (1 - "bit") dot y$.
Both sides are always computed, and the bit picks one.

The network is applied once per key press, like a recurrent network unrolled
one step at a time: the next board, score and best score that it outputs are
written back into its input cells by the host.

== Task environment

The environment is the game 2048 on a $4 times 4$ board. Each cell holds an
exponent $e$: 0 is an empty cell and $e >= 1$ is the tile $2^e$, so the largest
tile, $2^17 = 131072$, is $e = 17$. An arrow key slides every tile as far as it
can go in that direction. Two equal neighbours merge into one tile of twice the
value, each tile at most once per move, and the merged value is added to the
score. After a move that changes the board, a 2 (probability 0.9) or a 4
(probability 0.1) appears in a random empty cell. The game is won once a tile
reaches $2^11 = 2048$, and is over when no move changes the board.

The reference rules are `rules.ts`, about 100 lines of plain JavaScript. All of
the numbers that the game logic uses are small whole numbers, and FP32 stores
every whole number in $[-2^24, 2^24]$ exactly @goldberg1991floating, so the
network can compute the rules exactly.

The inputs of the network for one key press are:

- the 16 board exponents, the score and the best score (its state);
- 5 key bits (left, right, up, down, new game), at most one of them 1;
- 2 random draws for new tiles. Each draw is a whole number
  $s in [0, 720720)$ and a bit for "4 instead of 2". The host draws them with
  `Math.random()`, since a network can't.

== The network

The network has four parts. We describe the first three, which are the game
logic. The fourth part animates the tiles with springs. It is not part of the
rules, but it is computed by the same network.

*1. Every move is a move to the left.* Instead of 4 slide circuits, the network
reads the board in the order of the pressed arrow. "Row" $l$ position $p$ is
$sum_d "key"_d dot "board"["lineCell"(d, l, p)]$ over the 4 directions $d$. Only
the pressed key's term is nonzero. Writing the rows back uses the same sum the
other way around.

*2. Sliding one row* (`slideRowLeft`, @sec:slide).

*3. The board after the key.* The board changed if not all 16 cells are equal
to the old board. A new tile goes into the $k$-th empty cell in reading order,
with
$ k = floor((s dot n) / 720720) $
where $n$ is the number of empty cells. The network computes $k$ as the number
of thresholds $m dot 720720$, $m = 1, dots, 15$, that $s dot n$ reaches. Since
$720720$ is the least common multiple of $1, dots, 16$, every empty cell gets
exactly $720720 slash n$ of the possible values of $s$, so each empty cell is
equally likely. Since $s dot n < 720720 dot 16 = 11531520 < 2^24$, the product is
exact in FP32. The score adds $sum_s "merges"_s dot 2^("packed"_s + 1)$ for every
row. Winning is "some cell $>= 11$", and game over is "no cell is 0 and no two
neighbours are equal".

== Sliding one row <sec:slide>

The reference `slideLine` filters out the empty cells, merges equal neighbours
in a `for` loop, and packs the result again. The network does the same three
steps without a loop. For a row $r_0, dots, r_3$ of exponents:

+ *Pack.* $"occupied"_p = [r_p >= 1]$. A tile lands in the slot numbered by how
  many tiles are before it: $"tilesBefore"_p = sum_(q < p) "occupied"_q$. The bit
  matrix $"packedFrom"_(s,p) = "occupied"_p and ["tilesBefore"_p = s]$ says that
  the tile at position $p$ lands in slot $s$, and
  $"packed"_s = sum_p "packedFrom"_(s,p) dot r_p$.
+ *Merge.* $"merges"_s = "filled"_(s+1) and ["packed"_s = "packed"_(s+1)] and
  not "merges"_(s-1)$, for $s = 0, 1, 2$, and $"merges"_3 = 0$. This is a chain
  of 3 steps, since a row has 3 neighbour pairs.
+ *Pack again.* Slot $s$ survives if it holds a tile that did not merge into
  the slot before it. A surviving tile moves left by the number of merges before
  it, to $"finalSlot"_s = s - sum_(j <= s - 2) "merges"_j$. A second bit matrix,
  $"lands"_(s,f) = "survives"_s and ["finalSlot"_s = f]$, places it, and
  $"line"_f = sum_s "lands"_(s,f) dot ("packed"_s + "merges"_s)$.

@tab:example shows these values for one row. The steps also produce, for every
final slot, the position its tile came from, which the animation uses.

#figure(
  table(
    columns: 5,
    align: center,
    table.header[][*0*][*1*][*2*][*3*],
    [row $r$ (tile)], [1 (2)], [0 (·)], [1 (2)], [1 (2)],
    [occupied], [1], [0], [1], [1],
    [tilesBefore], [0], [1], [1], [2],
    [packed], [1], [1], [1], [0],
    [merges], [1], [0], [0], [0],
    [survives], [1], [0], [1], [0],
    [finalSlot], [0], [1], [1], [2],
    [line (tile)], [2 (4)], [1 (2)], [0 (·)], [0 (·)],
  ),
  caption: [The row 2 · 2 2 slid left. Columns are positions or slots.
    `packedFrom` has its 1s at $(0,0), (1,2), (2,3)$ and `lands` at $(0,0), (2,1)$.
    The row scores 4.],
) <tab:example>

== Validation

+ *Unit tests of the reference rules.* Edge cases of `slideLine`, e.g.
  $[2, 2, 2, 2] -> [4, 4]$, and $[4, 2, 2, 0] -> [4, 4]$ rather than $[8]$.
+ *Exhaustive row test.* Every row of exponents in $0, dots, 17$
  ($18^4 = 104976$ rows) slid by the network in all 4 directions, compared with
  `slideLine` on the slid row and the points it scores. We read the network's
  slid rows from the inspector outputs, before the new tile is spawned.
+ *Differential testing.* Complete games, from a new game until game over,
  played by an agent that presses a uniformly random arrow key. The network and
  `rules.ts` get the same random draws. After every key press we compare the
  board, score, best score, won bit and game over bit.
+ *Ranges.* handwired tracks a range for every value in the circuit and checks
  at every evaluation that the state cells stay inside their declared ranges.
  We read the largest bound over the game logic's values.
+ *Cost.* Number of operations and weights, depth (the longest chain of
  operations from the inputs) and time per key press, compared with the plain
  rules.

= Results

== Quantitative results

All numbers come from running the code in `game2048/` with Bun 1.4.5 on an
Apple Silicon laptop, on the CPU.

*Exactness.* Of the 104,976 rows, 971 would merge two $2^17$ tiles into
$2^18$, which is outside the declared range of a cell (the board can't hold two
$2^17$ tiles in a real game, see Limitations). The other 104,005 rows were
checked in all 4 directions, i.e. 416,020 slides, and the network's row and
points were equal to `slideLine` in every case. In the differential test, the
network and `rules.ts` agreed after every one of 141,872 key presses in 1,000
games (seeds 1 to 1,000), each played until game over.

#figure(
  table(
    columns: 2,
    align: (left, right),
    table.header[*Check*][*Result*],
    [Rows slid (104,005 rows $times$ 4 directions)], [416,020],
    [Rows that differ from `slideLine`], [0],
    [Games played to game over], [1,000],
    [Key presses compared], [141,872],
    [Key presses that differ from `rules.ts`], [0],
  ),
  caption: [Exactness checks.],
) <tab:exact>

*Size and depth.* @tab:cost splits the network by part. The game logic is
1,976 operations. The animation takes 5,114 more, for 7,090 operations and
15,563 weights in total. The next board, score and best score are at depth 48,
and the won and game over bits at depth 52. The slide ends at depth 21. Most of
the rest is spawning: counting the empty cells, comparing $s dot n$ with the 15
thresholds and finding the $k$-th empty cell, once for each of the two draws,
since the second draw reads the board after the first.

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    table.header[*Part*][*Operations*][*Deepest operation*],
    [1. read rows in the arrow's order], [82], [2],
    [2. slide 4 rows], [1,136], [21],
    [3. write rows back], [180], [27],
    [3. spawn a tile (two draws)], [399], [48],
    [3. score, won, game over], [179], [52],
    [4. animation (springs)], [5,114], [62],
    [*Total*], [*7,090*], [*62*],
  ),
  caption: [Operations per part of the network. Depth counts the longest chain
    of operations from the inputs.],
) <tab:cost>

Of the 7,090 operations, 1,575 are affine, 2,554 are ReGLUs, 2,944 are products,
16 are table reads and 1 is a Boolean operation.

*Ranges.* Every value in the game logic lies within $[-2^24, 2^24]$ by the
range analysis. The largest bound, exactly $2^24$, is the score's declared
range. The spring animation does have values without a finite bound in that
analysis. Its state cells are only checked at runtime.

*Speed.* Over the 141,872 key presses, one key press took 0.27 ms on average
through the network, including the host and the springs. 200,000 key presses
through `rules.ts` took 1.0 to 1.1 #sym.mu\s each, so the network is about 250
times slower on the CPU.

*Random agent.* The scores and largest tiles of the 1,000 random games are in
@tab:agent. No game reached 2048. The median score was 1,044 (minimum 120,
maximum 5,156, mean 1,095).

#figure(
  table(
    columns: 7,
    align: right,
    table.header[*Largest tile*][16][32][64][128][256][512],
    [*Games*], [2], [67], [390], [462], [77], [2],
  ),
  caption: [Largest tile at game over, over 1,000 games of the random agent.],
) <tab:agent>

== Qualitative results

The game is playable in a browser (`bun run start:2048`). The inspector panel
beside the board shows one row's slide after each arrow key, read straight from
the network's own values: `occupied`, `tilesBefore`, `packedFrom`, `packed`,
`merges`, `survives`, `finalSlot`, `lands` and `line`. The bit matrices are drawn
as wires from where a tile was to where it goes. Hovering over a value shows the
JavaScript it stands for and the weighted sum that produced it, e.g. `merges[0]`
as `relu(filled[1] + equal − 1)`. The panel also shows a bar chart of the
operations at each depth, coloured by part.

#figure(
  image("media/inspector.png"),
  caption: [The game after a few moves, and the inspector after the last left
    arrow: row 3 went from 8 8 · · to 16 · · ·. Every value in the panel is read
    from the network.],
) <fig:inspector>

= Discussion

== Limitations

- *No expectimax agent.* The proposal planned an expectimax agent
  @russell2021aima, which was not built. The games were played by a random
  agent, which never got past a 512 tile in 1,000 games, so states with
  large tiles were only covered by the exhaustive row test, not by full games.
- *Fixed board size.* The network is built for a $4 times 4$ board. Another size
  means building a new network, which the builder code can do, but we did not
  test it.
- *The largest tile.* A cell holds exponents up to 17. Merging two $2^17$ tiles
  would give an exponent of 18, which the runtime check rejects. A real game
  can't reach this: making a second $2^17$ tile takes 16 tiles at once
  ($2^16, dots, 2^3$ and two 4s), which leaves no cell for the first one. The
  network does not check this itself.
- *Cost.* The network is much slower than the plain rules on a CPU, since it
  computes both sides of every choice and every possible move direction.
- *Randomness.* The network can't make random numbers. It depends on the host
  for its random draws.

== Future work

- Implement the expectimax agent and run the differential test on its games,
  which reach larger tiles.
- Write the slide as a RASP program, compile it with Tracr, and compare the
  size, depth and exactness of the two networks.
- Reduce the depth of the game logic. The second spawn, which only a new game
  uses, reads the board after the first spawn, so the two spawns run one after
  the other. A new game could place both tiles from one draw instead.
- Run the network on the GPU with WebGPU and measure many games at once.

== Implications

The results show that a complete game with randomness and state can be written
as a fixed network with hand-picked weights, and that it can be checked to be
exact. The same "compute every case, then pick one with a bit" approach costs
much more than the plain program, so it is useful when the hardware runs
fixed lists of matrix operations well (e.g. GPUs and neural accelerators), or
when one wants a network whose correct explanation is known, as with Tracr.

= Conclusion

Objectives 1, 3 and 4 were met: the rules are a fixed network of 1,976
operations (7,090 with the animation), with every weight picked by hand, and
the inspector shows its inner values. Objective 2 was met for every row that
can occur and for all 141,872 key presses of 1,000 random games. The planned
expectimax agent was not built.

= Implementation

The code is on GitHub at
#link("https://github.com/james-yap/handwired/tree/main/game2048")[github.com/james-yap/handwired],
in the folder `game2048/`. `README.md` there explains how to run the game
(`bun run start:2048`) and the tests (`bun test game2048`).

#bibliography("refs.bib", title: "References")
