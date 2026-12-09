"""Two players for the game. Both use the network as their only model of the rules.

- `random_agent` presses a uniformly random arrow.
- `Expectiminimax` looks 2 moves ahead (Lecture 3, adversarial search with chance nodes). The player picks the move
  with the highest expected value (a MAX node); the game then puts a 2 in one of the n empty cells, each with
  probability 1/n (a CHANCE node). The agent finds every outcome by asking the network, never by applying a rule.
"""

from dataclasses import dataclass

from game2048 import host
from game2048.rules import DIRECTIONS, SLOTS

WIN_VALUE = 100_000  # more than any score the game can reach before the 128 appears


@dataclass(frozen=True)
class State:
    board: tuple
    score: int
    won: int = 0
    game_over: int = 0


def random_agent(state, rng):
    return rng.choice(DIRECTIONS)


def leaf_value(state):
    """How good a state is when the search stops: a win is worth the most, a loss nothing, and otherwise the score
    plus the number of empty cells (more empty cells means more room to keep playing)."""
    if state.won:
        return WIN_VALUE
    if state.game_over:
        return 0
    return state.score + state.board.count(0)


class Expectiminimax:
    def __init__(self, network, depth=2):
        self.network = network
        self.depth = depth
        self.network_runs = 0  # batched runs of the network, for the measurements
        self.states_evaluated = 0  # states the network computed, summed over all batches

    def _run(self, boards, scores, directions, slots):
        self.network_runs += 1
        self.states_evaluated += len(boards)
        out = self.network.run(host.network_inputs(boards, scores, directions, slots))
        return [host.read_outputs(out, i) for i in range(len(boards))]

    def _values(self, states, depth):
        """The expectiminimax value of every state in `states`, `depth` moves deep, and the best move of each.

        All states at one level of the tree go through the network as one batch.
        """
        if depth == 0:
            return [leaf_value(s) for s in states], [None] * len(states)
        open_states = [i for i, s in enumerate(states) if not (s.won or s.game_over)]

        # MAX node: the 4 moves of every open state. A first run tells which moves change the board, and how many
        # empty cells the move leaves for the new 2.
        moves = [(i, d) for i in open_states for d in DIRECTIONS]
        outcomes = self._run([states[i].board for i, _ in moves], [states[i].score for i, _ in moves],
                             [d for _, d in moves], [0] * len(moves)) if moves else []

        # CHANCE node: the k-th empty cell gets the 2 for slots k * SLOTS / n up to the next one, so one slot per k
        # is enough to see every outcome, each with probability 1 / n.
        children, owners = [], []
        for move_index, ((i, d), outcome) in enumerate(zip(moves, outcomes)):
            if outcome["changed"]:
                n = outcome["empty_count"]
                for k in range(n):
                    children.append((states[i].board, states[i].score, d, k * SLOTS // n))
                    owners.append(move_index)
        results = self._run(*zip(*children)) if children else []
        child_states = [State(r["board"], r["score"], r["won"], r["game_over"]) for r in results]
        child_values, _ = self._values(child_states, depth - 1)

        totals = [0.0] * len(moves)
        counts = [0] * len(moves)
        for owner, value in zip(owners, child_values):
            totals[owner] += value
            counts[owner] += 1

        values = [leaf_value(s) for s in states]
        best = [None] * len(states)
        for move_index, (i, d) in enumerate(moves):
            if counts[move_index] == 0:
                continue  # the move changes nothing, so it isn't a real move
            expected = totals[move_index] / counts[move_index]
            if best[i] is None or expected > values[i]:
                values[i], best[i] = expected, d
        for i in open_states:
            if best[i] is None:
                values[i] = 0  # no move changes the board: the game is lost
        return values, best

    def __call__(self, state, rng):
        _, best = self._values([state], self.depth)
        return best[0] or DIRECTIONS[0]


def play(network, agent, rng, max_moves=10_000):
    """One game with `agent` choosing every move. Returns the final State and the number of moves."""
    game = host.Game(rng, network)
    moves = 0
    while not game.over() and moves < max_moves:
        game.press(agent(State(game.board, game.score), rng))
        moves += 1
    return State(game.board, game.score, game.won, game.game_over), moves
