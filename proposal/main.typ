#import "@preview/ilm:2.1.1": *

#set text(lang: "en")

#show: ilm.with(
  title: [COMP 3106 \ Final Project Proposal],
  authors: ("Ryushen Tan", "James Yap", "Ryan Zhang"),
  date: datetime(year: 2026, month: 11, day: 6),
  abstract: [
  Converting control flow into data flow.
  ],
  // preface: [
  //   #align(center + horizon)[
  //     Built with #emoji.heart \
  //     by our team #emoji.face.smile
  //   ]
  // ],
  bibliography: bibliography("refs.bib"),
  table-of-contents: none,
  // figure-index: (enabled: true),
  // table-index: (enabled: true),
  // listing-index: (enabled: true),
  appendix: (
    enabled: true,
    body: [
      = Building blocks

      On bits (0 or 1) and small whole numbers, each statement of a program
      becomes a handful of neurons. A loop with a fixed bound is unrolled, and an
      `if` computes both of its sides and lets a bit pick one.

      #figure(
        table(
          columns: 2,
          align: left,
          table.header[*Javascript*][*Hand-wired neurons*],
          [`!a`], [$1 - a$],
          [`a && b`], [$"ReLU"(a + b - 1)$],
          [`a || b`], [$a + b - "ReLU"(a + b - 1)$],
          [`a !== b` (XOR)], [$a + b - 2 dot "ReLU"(a + b - 1)$],
          [`x >= y`], [$"ReLU"(x - y + 1) - "ReLU"(x - y)$],
          [`x === y`], [$"ReLU"(1 - "ReLU"(x - y) - "ReLU"(y - x))$],
          [`c ? x : y`], [$"ReLU"(x - M(1 - c)) + "ReLU"(y - M c)$, for $0 <= x, y <= M$],
        ),
        caption: [Building blocks. $a, b, c$ are bits, $x, y$ are whole numbers.
          XOR needs the hidden ReLU, as a single neuron can't compute it.],
      ) <tab:gates>

      = Preliminary scribbles

      #figure(
        image("media/relu_scribbles.png"),
        caption: [Preliminary scribbles of work on the proof-of-concept game to be created],
      ) <fig:scribbles>
    ],
  ),
  chapter-pagebreak: false,
)

= Background

The inspiration for this project came from a
#link("https://news.ycombinator.com/")[Hackernews] submission. See: 
#link("https://github.com/chenglou/handwired")[chenglou/handwired] on GitHub.

"handwired" is an experimental project that turns Javascript code into 
Neural Networks. It is not simply a compiler that turns arbitrary Javascript
into Neural Network layers. Instead, handwired supplies a library for 
hand-writing exact neural networks out of program logic. It provides a
compiler that packs these neural network descriptors (handwired calls these 
_"circuits"_) into tensor layers, which run either on the CPU in plain Javascript
or in parallel on the GPU by emitting WGSL (WebGPU).

There is also an experimental compiler (in handwired's `lab/trace-compiler`)
that compiles a defined numeric subset of TypeScript into handwired circuits
(ostensibly, handwired's representation of neural networks, defined imperatively
using Javascript code) by walking the Abstract Syntax Tree (AST).

For the purpos of learning, we will not utilize this experimental compiler.
Rather, we shall wire these neural networks by hand (pun intended.
"hand-wired handwired", see?) by starting with some fundamental basic building blocks.

= Objectives

The primary objective of this project is to explore the feasibility of 
expressing algorithms and logic in terms of data flow using Neural Networks to 
replace traditional control flow operators such as `if`, `else`, `for`, `while`, etc.

On the topic of the creation of neural networks, some reflexive techniques
that come to mind include gradient descent or minimizing various loss functions
(such as cross-entropy, KL-divergence, MSE, etc.) using some form of
optimzer (such as SGD for simple models, momentum for CNNs, RMSProp for RNNs 
and LSTMs, AdamW for Transformers and LLMs).

In this project, we take a separate approach. We select and design weights
intentionally to build specific binary or continuous logic functions and gates.

We have chosen to represent the game "2048" entirely with neural networks.
We will define handwired NN circuits using Javascript. Control structures such
as `if/else`, `for`, `while`, and equality/comparison operators ($>=$, $<=$, etc)
are used only to express and build the handwired NN circuits.

During the actual execution of the compiled game, the game logic uses no control
structures: every key press runs the exact same fixed list of operations, no matter
what is on the board. Branching only exists in the Javascript host (the occasional
browser APIs necessary to deal with user interactions, etc.), and the host never
looks at the rules. The game logic will be handled exclusively by the final
compiled neural network, running in a Javascript host that is used only for
lifecycle management, input processing and supplying random numbers (a network
can't call `Math.random()`).

We are *not* building a 2048 solver using fancy SOTA RL techniques in this project 
(though a case for follow-up work could be made for it). A simple expectimax
agent will play the game (see Methods), but only to exercise and test the network,
not to chase high scores. Rather, we want to
represent the game itself using matrix multiplication operations combined
with ReLUs and ReGLUs such that the traditional control flow of imperative
languages such as Typescript will be turned into a numeric data flow operations.

The game "2048" was aptly chosen especially due to numeric nature (2048 deals only
with whole number integers. Also, they are powers of 2: $2^e "where" e=1, 2, 
dots$).

We also want to build sketches and diagrams that illustrate the various parts of
the network: how each gate is wired, how a row slides, how a tile spawns. These
won't be exhaustive (for example, we probably won't deal with animations etc.,
just the core logic), but the idea is that we want to have really good intuition,
documentation and learning out of this, not just a working game (some early
scribbles are in @fig:scribbles).

= Methods

The method is hand-designed neural networks: classic artificial neurons
$y = "ReLU"(w dot x + b)$, with $"ReLU"(x) = max(0, x)$, where every weight $w$
and bias $b$ is picked by us instead of learned. The handwired library
(TypeScript) does the plumbing: our builder code runs once, appends neurons to a
circuit, and the compiler turns the circuit into one fixed list of weighted sums,
products and ReLUs. The building blocks (logic gates, comparisons, `if`) are in
@tab:gates.

A random agent and a simple expectimax agent @russell2021aima, in plain
TypeScript, play the network version of the game to stress-test it. Next to the
board, an inspector panel draws the network's own internal values for the last
move, read straight off its wires, so one can watch a row slide inside the
network.

= Environment

There is no dataset: the environment is the game 2048 itself, on a $4 times 4$
board. Each cell holds an exponent $e$: 0 is an empty cell and $e$ is the tile
$2^e$. The four arrow keys slide all tiles, two equal neighbours merge (at most
once per move) and the merged value is added to the score. After every move that
changes the board, a 2 (90%) or a 4 (10%) appears in a random empty cell. The
winning condition is 2 to the 11 ($e = 11$), and the game is over when no move is
possible.

Every value is a small whole number, which FP32 handles exactly (below $2^24$),
so the network can compute the rules exactly, not approximately. A plain
Javascript version of the rules is the reference we test against.

= Validation

A hand-wired network is either exactly the game or it has a bug, so the
validation is mostly about exactness, then about cost.

+ *Exhaustive and edge-case tests.* Each building block over its whole input
  range, e.g. every pair of exponents $0, dots, 17$ for the comparisons. The
  slide circuit over _every_ possible row ($18^4$ = 104,976 rows) in all 4
  directions, against the plain Javascript slide. Plus the classic cases:
  $[2, 2, 2, 2] -> [4, 4]$, and $[4, 2, 2, 0] -> [4, 4]$ rather than $[8]$.
+ *Differential testing.* Many seeded games (e.g. 1,000, played by the random
  and expectimax agents and by mashed keys), with the network and the reference
  side by side. After every move we compare the board, score, best score, won and
  game over. The metric is the number of mismatching moves, and the target is 0.
  We also check that for every $n = 1, dots, 16$, each empty cell receives
  exactly $720720 slash n$ of the slot values.
+ *Numeric exactness.* A range analysis over every wire, showing that every
  intermediate value is a whole number in $(-2^24, 2^24)$, with the bounds also
  asserted at runtime during the tests.
+ *Cost.* Neuron and operation count, depth (the longest chain of operations,
  i.e. the number of layers), number of weights, and time per move of the network
  vs. the plain Javascript rules.

= Description of novelty

Neural networks are normally trained to approximate something. We go the other
way: no training data and no gradient descent, every weight is picked by hand
from the game's logic, so the network _is_ the game, exactly, and we can check it
move by move. None of handwired's own examples is a game, so a full interactive
game with randomness is new territory for it.

This works because threshold neurons can build any logic gate
@mcculloch1943logical (XOR needs a hidden layer @minsky1969perceptrons), and AND
plus NOT can build any Boolean function. Recurrent networks with unbounded
precision are even Turing complete @siegelmann1995computational, but 2048 doesn't
need that: the board is finite, so one fixed network, run once per key press with
its output fed back as its next input, is enough.

= Schedule

Members: Ryushen Tan (RT), James Yap (JY), Ryan Zhang (RZ). Each week ends with
its milestone committed to GitHub.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: left,
    table.header[*Week*][*Dates*][*Milestones*],
    [1], [Nov 9 -- 13],
    [Plain Javascript reference rules and the test harness (JY). Building blocks
      of @tab:gates with exhaustive tests (RT). Sketches of the gates (RZ).],
    [2], [Nov 16 -- 20],
    [Slide-a-row circuit and the exhaustive row test (RT). Rotate and write back
      over the 4 directions (JY). Diagrams of pack, merge, pack (RZ).],
    [3], [Nov 23 -- 27],
    [Spawn, score, won and game over circuits (JY). Random and expectimax agents
      (RZ). Page with board rendering and key input (RT).],
    [4], [Nov 30 -- Dec 4],
    [Inspector panel (RT). Differential testing, range analysis and cost metrics
      (JY). Agent experiments, diagrams finished (RZ).],
    [5], [Dec 7 -- 11],
    [Demo (all), report and README (all). Implementation and report due Dec 11.],
  ),
  caption: [Weekly milestones, starting the week after the proposal.],
)

/*
= Layout
The template uses `A4` as its page size, you can specify a different
#link("https://typst.app/docs/reference/layout/page#parameters-paper")[paper
size string] using:

```typst
#show: ilm.with(
  paper-size: "us-letter",
)
```

'Ilm display's its content in the following order:
+ Cover page (unless disabled)
+ Preface page (if defined)
+ Table of contents (unless disabled)
+ Body (your main content)
+ Appendix (if defined)
+ Bibliography (if defined)
+ Indices (if enabled) --- index of figures (images), tables, or listings (code
  blocks)

== Cover
By default, 'Ilm generates a cover/title page with a title, author(s), date, and
abstract:

```typst
#show: ilm.with(
  title: [Your Title],
  authors: "Author Name",
  abstract: [Your content goes here],
)
```

Only the `title` and `authors` fields are necessary; `date` (default:
`datetime.today()`) and `abstract` are optional.

=== Multiple authors
You can specify multiple authors by providing an array. Authors will be
displayed on separate lines on the cover page, with font size automatically
adjusted based on the number of authors:

```typst
#show: ilm.with(
  title: [Your Title],
  authors: ("John Doe", "Jane Smith", "Max Mustermann"),
)
```

The `authors` parameter accepts either a string (single author) or an array of
strings (multiple authors).

=== Date format

By default, the date is shown in the format: `MMMM DD, YYYY`. You can change the
date format by specifying a different format string:

```typst
#show: ilm.with(
  date-format: "[month repr:long] [day padding:zero], [year repr:full]",
)
```

See Typst's
#link("https://typst.app/docs/reference/foundations/datetime/#format")[official
documentation] for more info on how date format strings are defined.

=== Customizing the cover page
You have full control over the cover page behavior:

*No cover page:*
```typst
#show: ilm.with(
  cover-page: none,
)
```

*Custom cover page:*
```typst
#show: ilm.with(
  cover-page: [
    #align(center + horizon)[
      #text(4em)[*My Custom Title*]
      #v(2em)
      #text(2em)[Subtitle]
      #v(1em)
      #text(1.2em)[Author Name]
    ]
  ],
)
```

When you provide custom content, 'Ilm will automatically wrap it in a `page()`
for you. The `title`, `authors`, `date`, and `abstract` parameters are still
used for document metadata even when a custom cover page is provided.

#emoji.fire Tip: if your custom cover page is complex, define it in a separate
file and import it:

```typst
#show: ilm.with(
  cover-page: [#include "custom-cover.typ"],
)
```

== Preface
The preface content is shown on its own separate page after the cover page.

You can define it using:

```typst
#show: ilm.with(
  preface: [
    = Preface Heading
    Your content goes here.
  ],
)
```

#emoji.fire Tip: if your preface is quite long then you can define it in a
separate file and import it in the template definition like so:

```typst
#show: ilm.with(
  // Assuming your file is called `preface.typ` and is
  // located in the same directory as your main Typst file.
  preface: [#include "preface.typ"],
)
```

== Table of Contents
By default, 'Ilm display a table of contents before the body (your main
content). You can disable this behavior using:

```typst
#show: ilm.with(
  table-of-contents: none,
)
```

The `table-of-contents` option accepts the result of a call to the `outline()`
function, so if you want to customize the behavior of table of contents then you
can specify a custom `outline()` function:

```typst
#show: ilm.with(
  table-of-contents: outline(title: "custom title"),
)
```

See Typst's #link("https://typst.app/docs/reference/model/outline/")[official
documentation] for more information.

== Body
By default, the template will insert a
#link("https://typst.app/docs/reference/layout/pagebreak/")[pagebreak] before
each chapter, i.e. first-level heading. You can disable this behavior using:

```typst
#show: ilm.with(
  chapter-pagebreak: false,
)
```

== Appendices
The template can display different appendix, if you enable and define it:

```typst
#show: ilm.with(
  appendix: (
    enabled: true,
    title: "Appendix", // optional
    heading-numbering-format: "A.1.1.", // optional
    body: [
      = First Appendix
      = Second Appendix
    ],
  ),
)
```

The `title` and `heading-numbering-format` options can be omitted as they are
optional and will default to predefined values.

#emoji.fire Tip: if your appendix is quite long then you can define it in a
separate file and import it in the template definition like so:

```typst
#show: ilm.with(
  appendix: (
    enabled: true,
    // Assuming your file is called `appendix.typ` and is
    // located in the same directory as your main Typst file.
    body: [#include "appendix.typ"],
  ),
)
```

== Bibliography
If your document contains references and you want to display a
bibliography/reference listing at the end of the document but before the indices
then you can do so by defining `bibliography` option:

```typst
#show: ilm.with(
  // Assuming your file is called `refs.bib` and is
  // located in the same directory as your main Typst file.
  bibliography: bibliography("refs.bib"),
)
```

The `bibliography` option accepts the result of a call to the `bibliography()`
function, so if you want to customize the behavior of table of contents then you
can do so by customizing the `bibliography()` function that you specify here.
See Typst's
#link("https://typst.app/docs/reference/model/bibliography/")[official
documentation] for more information.

== Indices
The template also displays an index of figures (images), tables, and listings
(code blocks) at the end of the document, if you enable them:

```typst
#show: ilm.with(
  figure-index: (
    enabled: true,
    title: "Index of Figures" // optional
  ),
  table-index: (
    enabled: true,
    title: "Index of Tables" // optional
  ),
  listing-index: (
    enabled: true,
    title: "Index of Listings" // optional
  ),
)
```

The `title` option can be omitted as it is optional and will default to
predefined values.

== Footer
By default, 'Ilm displays page numbers in the footer with alternating alignment
(left on even pages, right on odd pages). If a page does not begin with a
chapter, the chapter's name is shown alongside the page number.

Look at the page numbering for the current page. It should show "#upper[Layout]"
next to the page number because the current subheading _Footer_ is part of the
_Layout_ chapter.

When we say chapter, we mean the the first-level or top-level heading which is
defined using a single equals sign (`=`).

=== Customizing page numbering
You can customize the page numbering style in footer or disable it entirely:

*Disable page numbering:*
```typst
#show: ilm.with(
  footer: none,
)
```

*Different styles:*
```typst
// Alternating sides with chapter name (default)
#show: ilm.with(
  footer: "page-number-alternate-with-chapter",
)

// Left-aligned with chapter name
#show: ilm.with(
  footer: "page-number-left-with-chapter",
)

// Right-aligned with chapter name
#show: ilm.with(
  footer: "page-number-right-with-chapter",
)

// Centered page number only (no chapter name)
#show: ilm.with(
  footer: "page-number-center",
)

// Left-aligned page number only (no chapter name)
#show: ilm.with(
  footer: "page-number-left",
)

// Right-aligned page number only (no chapter name)
#show: ilm.with(
  footer: "page-number-right",
)
```

= Text
Typst defaults to English for the language of the text. If you are writing in a
different language then you need to define you language before the 'Ilm template
is loaded, i.e. before the `#show: ilm.with()` like so:

```typst
#set text(lang: "de")
#show: ilm.with(
  // 'Ilm's options defined here.
)
```

By defining the language before the template is loaded, 'Ilm will set title for
bibliography and table of contents as per your language settings as long as you
haven't customized it already.

== External links
'Ilm adds a small maroon circle to external (outgoing) links
#link("https://github.com/talal/ilm")[like so].

This acts as a hint for the reader so that they know that a specific text is a
hyperlink. This is far better than #underline[underlining a hyperlink] or making
it a #text(fill: blue)[different color]. Don't you agree?

If you want to disable this behavior then you can do so by setting the
concerning option to `false`:

```typst
#show: ilm.with(
  external-link-circle: false,
)
```

== Blockquotes
'Ilm also exports a `blockquote` function which can be used to create
blockquotes. The function has one argument: `body` of the type content and can
be used like so:

```typst
#blockquote[
  A wizard is never late, Frodo Baggins. Nor is he early. He arrives precisely
  when he means to.
  --- Gandalf
]
```

The above code will render the following:

#blockquote[
  A wizard is never late, Frodo Baggins. Nor is he early. He arrives precisely
  when he means to.
  --- Gandalf
]

== Small- and all caps
'Ilm also exports functions for styling text in small caps and uppercase,
namely: `smallcaps` and `upper` respectively.

These functions will overwrite the standard
#link("https://typst.app/docs/reference/text/smallcaps/")[`smallcaps`] and
#link("https://typst.app/docs/reference/text/upper/")[`upper`] functions that
Typst itself provides. This behavior is intentional as the functions that 'Ilm
exports fit in better with the rest of the template's styling.

Here is how Typst's own #std-smallcaps[smallcaps] and #std-upper[upper] look
compared to the 'Ilm ones:\
#hide[Here is how Typst's own ] #smallcaps[smallcaps] and #upper[upper]

They both look similar, the only difference being that 'Ilm uses more spacing
between individual characters.

If you prefer Typst's default spacing then you can still use it by prefixing
`std-` to the functions:

```typst
#std-smallcaps[your content here]
#std-upper[your content here]
```

== Tables
In order to increase the focus on table content, we minimize the table's borders
by using thin gray lines instead of thick black ones. Additionally, we use small
caps for the header row. Take a look at the table below:

#let unit(u) = math.display(math.upright(u))
#let si-table = table(
  columns: 3,
  table.header[Quantity][Symbol][Unit],
  [length], [$l$], [#unit("m")],
  [mass], [$m$], [#unit("kg")],
  [time], [$t$], [#unit("s")],
  [electric current], [$I$], [#unit("A")],
  [temperature], [$T$], [#unit("K")],
  [amount of substance], [$n$], [#unit("mol")],
  [luminous intensity], [$I_v$], [#unit("cd")],
)

#figure(caption: ['Ilm's styling], si-table)

For comparison, this is how the same table would look with Typst's default
styling:

#[
  #set table(inset: 5pt, stroke: 1pt + black)
  #show table.cell.where(y: 0): it => {
    v(0.5em)
    h(0.5em) + it.body.text + h(0.5em)
    v(0.5em)
  }
  #figure(caption: [Typst's default styling], si-table)
]

= Code
== Custom font and size
'Ilm uses the Iosevka @wikipedia_iosevka font for raw text instead of the
default DejaVu Sans Mono. If Iosevka is not available then the template will
fall back to DejaVu Sans Mono.

#[
  #let snip(cap) = figure(caption: cap)[
    ```rust
    fn main() {
        let user = ("Adrian", 38);
        println!("User {} is {} years old", user.0, user.1);

        // tuples within tuples
        let employee = (("Adrian", 38), "die Mobiliar");
	println!("User {} is {} years old and works for {}", employee.0.1,
	employee.0.1, employee.1);
    }
    ```
  ]

  #show raw: set text(font: "DejaVu Sans Mono")
  For comparison, here is what `code` in DejaVu Sans Mono looks like:
  #snip("Code snippet typeset in DejaVu Sans Mono font")

  #show raw: set text(font: ("Iosevka", "DejaVu Sans Mono"))
  and here is how the same `code` looks in Iosevka:
  #snip("Code snippet typeset in Iosevka font")
]

In the case that both code snippets look identical then it means that Iosevka is
not installed on your computer.

You can use Typst's default raw text formatting by setting the `raw-text` option
to a special string:

```typst
#show: ilm.with(
  raw-text: "use-typst-default",
)
```

Alternatively, you can specify your own custom font and size using a dictionary:

```typst
#show: ilm.with(
  raw-text: (
    // font takes a list of fonts in order of priority.
    font: ("JetBrains Mono", "Cascadia Mono"),
    size: 10pt,
  ),
)
```
*/
