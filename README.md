# Take It Easy — engine, RL environment and a trained agent

A faithful, test-verified implementation of Peter Burley's _Take It Easy_ (1983),
plus a self-play training stack that learns to play it well.

**Current status: working end to end.** The trained agent scores **92.8 points per
round** (95% CI `[91.1, 94.5]`, 1000 rounds) versus **87.9** for a strong greedy
heuristic and **11.3** for random play. Training took 20 iterations / 400 000
self-play games in **~17 minutes on a laptop CPU**.

```
pip install -e ".[train,dev]"

# 1. seed a base network (fast: ~17 min)
python -m takeiteasy train --iterations 20 --games 20000

# 2. evolve a population, warm-started from it (recommended)
python -m takeiteasy evolve --generations 18 --population 6 \
    --init-from checkpoints/best.pt --out checkpoints/evolution

# 3. measure and play
python -m takeiteasy bench  --episodes 1000     # points/round for each agent
python -m takeiteasy play   --hints             # play yourself
python -m takeiteasy league --episodes 500      # Elo round-robin
pytest                                          # 150 tests
```

---

## 1. The game, precisely

- **Board** — a hexagon of side 3: **19 hexagonal cells**.
- **Lines** — **15** edge-to-edge lines, 5 in each of three directions, with
  lengths `3, 4, 5, 4, 3` per direction. Every cell lies on exactly 3 lines.
- **Tiles** — **27** tiles, each a triple-cross of three numbered stripes.
  Because numbers must stay upright, each stripe family is locked to one axis:

    | axis                     | stripe values | board direction        |
    | ------------------------ | ------------- | ---------------------- |
    | vertical                 | `{1, 5, 9}`   | `DIRECTION_VERTICAL`   |
    | lower-left → upper-right | `{2, 6, 7}`   | `DIRECTION_LOWER_LEFT` |
    | upper-left → lower-right | `{3, 4, 8}`   | `DIRECTION_UPPER_LEFT` |

    Three independent 3-value choices give exactly `3 × 3 × 3 = 27` tiles. A tile is
    the ordered triple `(vertical, lower_left, upper_left)`, encoded as
    `index = a*9 + b*3 + c`.

- **Play** — the caller draws a tile uniformly at random from the bag and
  announces it; **every** player places a copy anywhere on their own board.
  After 19 draws all boards are full. There is no adjacency constraint.
- **Scoring** — a line scores `length × stripe value` if **every** cell on it
  carries the same stripe value; one mismatching tile breaks it to zero.
- **Bounds** — maximum board score is **307** (16 distinct configurations,
  reproduced by two independent solvers in `tests/test_max_score.py`).
  Typical: `<150` beginner, `150` good, `200` very good, `250` excellent.

### The subtle part: bag accounting

A round draws **19 of the 27 tiles**, so **8 tiles are never used**. With `e`
empty cells and one tile in hand, `e − 1` more tiles will be drawn from a bag of
`e + 7` tiles. The endgame is therefore **not** a bijection between tiles and
cells — getting this wrong silently produces wrong "optimal" values. It is
encoded once in `baselines/exact_tail.py::bag_size` and covered by tests.

## 2. Why this is a well-posed RL problem

The bag contents are public: every player sees which of the 27 tiles remain.
So the game is **perfect information with an unknown draw order**, i.e. a
single-agent MDP with a chance node over a horizon of 19 decisions.

The optimal value satisfies

```
V(board, M, n) = score(board)                              if n == 0
V(board, M, n) = mean_{t ∈ M} max_{cell empty} V(place(t, cell), M∖{t}, n−1)
```

Starting from `V(empty, all 27, 19)` defines the **optimal expected score**. The
recursion is order-independent, which is what makes the exact endgame solver and
the clairvoyant oracle possible.

There is no player interaction, so "agents play against each other" means: every
agent faces the **same draw sequence** and their **points-per-round** are
compared. That single number fully characterises strength, which is why it is the
primary metric here.

## 3. Implementation

### Package layout

| module                  | purpose                                                              |
| ----------------------- | -------------------------------------------------------------------- |
| `board.py`              | 19-cell axial geometry, 15 lines, adjacency, padding tables          |
| `tiles.py`              | the 27 tiles and index maps                                          |
| `scoring.py`            | line feasibility masks, scoring, `ScoreTracker` (incremental)        |
| `game.py`               | `GameState`: draws, action mask, observation encoding (647 floats)   |
| `env.py`                | Gymnasium environment (`TakeItEasyEnv`), sparse reward = board score |
| `numpy_batch.py`        | **vectorised batch simulator** — the workhorse for training          |
| `render.py`             | ASCII board and per-line score breakdown                             |
| `baselines/`            | `random`, `greedy`, `expectimax`, `mcts`, `exact_tail`               |
| `az/`                   | `net` (policy/value MLP), `selfplay`, **`search`** (expectimax), `trainer`, `evolution`, `agent` |
| `eval/`                 | `benchmark` (points/round, CI, head-to-head), `elo`                  |
| `league.py`             | shared-draw round-robin with Elo                                     |
| `cli.py`, `__main__.py` | `play` / `bench` / `train` / **`evolve`** / `league` commands        |

### The learning method

Deep MCTS was **tried and rejected for training**: the exact endgame solve is too
expensive to run inside every tree node (measured: 52 ms at 3 empty cells, 1.6 s
at 4, 33 s at 5), so the useful setting was unreachable. Play uses **expert
iteration with one-ply value lookahead**:

1. the policy head proposes moves;
2. the value head scores the **top-k candidate child boards** in a single batched
   forward pass (`k = 4` by default);
3. the played move is sampled from a softmax over those values, and the same
   distribution becomes the **policy target**;
4. the **value target** is the realised final score of the finished round.

Batching the lookahead is the key trick: 19 training environments advance in
lockstep, so one forward pass covers `19 × k` child boards.

### Two training modes

The package ships **two** trainers; the evolutionary one is the better of the two.

**`train` — sequential expert iteration.** One network improves in isolation. It
produces 93.2 points/round in ~17 minutes but plateaus around iteration 15.

**`evolve` — evolutionary population (recommended).** A population of networks
competes every generation; offspring improve from the best:

1. every individual plays the **same** draw sequences, so fitness is a
   luck-free comparison of points per round — this is the "networks play against
   each other" step;
2. the top `elite_count` individuals survive **unchanged** (so the best score can
   never regress);
3. each elite generates its **own** self-play data and its children are produced
   by **crossover** with another elite, trained on that data, then lightly
   mutated. The partner elite comes from the same set, so lineages mix;
4. a fraction of children are **pure mutants** (weight noise, no training) to keep
   exploring, and optional `--fresh` random immigrants prevent collapse.

Each elite trains its own children — training every child on one champion's data
would make siblings near-identical and the population would stop exploring.

Warm starting (`--init-from checkpoints/best.pt`) is the practical recipe: the
founders are copies of a trained checkpoint, the first exact and the rest
perturbed. The population then starts at ~95 points instead of re-spending games
on the early learning curve, and diversity comes from mutation.

### Observation (647 floats)

`19 × 28` board one-hot (`tile index + 1`, slot 0 = empty) · `15 × 4` line
feasibility bits · `27` bag bits · `27` hand one-hot · `1` fraction of
placements left.

## 4. Measured performance

All numbers on this laptop CPU, 4 threads.

> **Update — search depth is the real lever.** The agent below trains its policy
> inside a *one-ply* lookahead, and that caps it near **103**. Adding a deeper
> **policy-guided expectimax** at play time (`takeiteasy.az.search`) lifts the
> same network to **131** points/round, and does so *without extra training*.
> The old claim that "50-simulation MCTS scores ~117" could not be reproduced:
> on 8 fresh rounds it scores **102.5**, i.e. the same ≈103 ceiling. See
> "§4b Search depth" below.

### Agent strength — 500 **fresh** rounds (seed 424242, never seen in training)

| agent | points/round | std | p10 | max | s/game |
| ------------------------------ | ------------ | ---- | --- | --- | ------ |
| random                         | ~11          | 15   | 0   | 89  | —      |
| greedy (1-ply heuristic)       | 86.5         | 40.9 | 33  | 224 | —      |
| sequential `train`             | 93.2         | 26.7 | 58  | 190 | —      |
| evolutionary `evolve`          | 100.8–102.8  | 28   | 66  | 207 | —      |
| **+ depth-2 expectimax (w=4)** | **127.0**    | 27.6 | 91  | 203 | 0.36   |
| **+ depth-2 expectimax (w=6)** | **130.9**    | 26.6 | 97  | 209 | 0.43   |
| + depth-3 (4 sampled draws)    | ~131         | 26   | 92  | 177 | ~10    |

Depth-2 is *cheaper* per game than the one-ply agent (0.36 s vs 1.31 s) because it
batches every candidate board into a few forward passes, while the one-ply agent
runs 19 sequential forward passes through the scalar game loop.


### Evolution progress (warm-started, 18 generations, ~8 min)

```
gen  1  best  95.36        gen 10  best  99.09
gen  5  best  95.36        gen 13  best 100.82
gen  7  best  95.70        gen 18  best 101.59
```

The elite set means the reported best never regresses; the population mean rises
from 89 to 101, i.e. most individuals end up near the champion.

Cold-started evolution (random founders) reached only **72.3** in 15 generations
and ~180k games — evolution is a strong *refiner*, not a cheap *starter*. Run
`train` first, then `evolve`.

### Sequential training curve (20 iterations × 20 000 games)

```
iter  1  eval 28.57        iter 11  eval 80.81
iter  5  eval 61.87        iter 15  eval 90.62
iter 10  eval 80.81        iter 20  eval 96.03   (best checkpoint 96.44)
```

400 000 self-play games in ~17 min; plateau after iteration ~15.

### Headroom: search depth, not search method

Re-measuring the reference agents on identical fresh draws **all of them land at
the same ≈103 ceiling**, which is the crucial diagnostic:

| method                                       | points/round |
| -------------------------------------------- | ------------ |
| net, one-ply lookahead (k=4)                 | 102.8        |
| net, one-ply over **all 19** cells (k=19)    | 98.3         |
| 50-simulation MCTS (~4–6 plies)              | 102.5        |
| exact optimal play (offline, not reachable)  | ≈285 bound   |

The fact that a 4–6-ply MCTS ties a 1-ply net means the *value function* was
never the bottleneck — the **search depth** was. Ranking all 19 cells *hurts*
(98 vs 103): the value head only orders the near-tied top moves reliably, so the
policy prior must prune candidates. With that pruning, going one ply deeper
(`az.search`) adds **+28 points** with no retraining at all.

### Search depth (`takeiteasy.az.search`)

Policy-guided expectimax with value-net leaves. At each level only the top
`width` cells by the policy prior are expanded, and the next draw is averaged
exactly over the bag (or over `chance_samples` sampled draws past the root):

    V_1(board, bag, hand) = V_net(board + hand@cell)
    V_d(board, bag, hand) = mean_t max_cell V_{d-1}(board + hand@cell, bag\t, t)

```
tie-bench --checkpoint checkpoints/evolution_v2/best.pt \
          --agents neural --search-depth 2 --search-width 6
```

| depth | width | endgame | points/round | std | p10 | s/game |
| ----- | ----- | ------- | ------------ | --- | --- | ------ |
| 1     | 4     | –       | 103.4        | 28.2| 67  | 1.31   |
| 2     | 4     | –       | 127.0        | 27.6| 91  | 0.36   |
| 2     | 6     | –       | 130.9        | 26.6| 97  | 0.43   |
| 2     | 6     | ≤3 exact| **134.0**    | 24.3| 108 | 0.5    |
| 3     | 4     | –       | ~131         | 26  | 92  | ~10    |

Gains are **sublinear** in depth (102 → 127 → 131), so depth-2 (width 4–6) is the
sweet spot: nearly all of the benefit at a fraction of the cost. Beyond that,
the value head's error — not tree depth — becomes binding again. Stacking the
**exact endgame** on top (solve the last ≤3 moves optimally) nudges it further to
**134.0** with no measurable slowdown, and lowers the spread (std 26.6 → 24.3,
p10 97 → 108).

### The ceiling is ~250, so the target is reachable

`scripts/measure_optimal_ceiling.py` solves, with CP-SAT, the best assignment of
one 19-tile set to the board — the score a **clairvoyant** player gets with
perfect foresight. Over 25 random sets: **mean 250, min 235, max 273, p10 237**.
So a target of ~170 sits at ~68% of the physical ceiling: demanding but not
impossible, and squarely in the gap between the depth-2 agent (131) and the
offline optimum (250).

### Value bootstrapping does *not* compound (negative result)

It is tempting to make the value head predict the depth-2 search's root values
(`root_value_target`) and then play 1-ply. Measured: the value head's RMSE on
those labels fell 7.25 → 5.81, but **depth-2 play got worse (127.5 → 122.1)**.
The reason is self-reference: the depth-2 search's values are themselves shaped
by the net's one-ply lookahead, so fitting to them bakes the net's own bias back
in and inflates the absolute scale. The lesson is that bootstrapping must use
**ground-truth** labels (the exact solver), not a search that leans on the same
net.

### Why `evolve` plateaus at ~103

Evolution searches over *weights* for a network used inside a **fixed one-ply
lookahead**, so its objective's optimum is the one-ply search optimum (≈103). It
cannot change the search rule, only the policy inside it. Two secondary reasons
it crawls: the per-generation gain (~0.3 pts) is below the fitness noise
(~1.7 pts at `--eval-games 256`), so selection is near-neutral; and the mutation
scale explores a small ball. Evolution is a strong **refiner** (86→103) but it
was refining the wrong object. Deeper search + distillation is the path past it.
Attempts to distil the depth-2 policy back into a 1-ply net produced **no gain**
(101.5→101.1): the depth-2 edge lives in the search, not in the policy alone.


### Throughput

| configuration                                 | games/min   | ms/game |
| --------------------------------------------- | ----------- | ------- |
| vectorised engine, no net (random play)       | ~3 600 000  | 0.017   |
| net in the loop, policy only (k=1)            | ~83 000     | 0.7     |
| **net in the loop, k=4 lookahead (training)** | **~40 000** | **1.5** |
| trained agent playing a single game (k=4)     | ~620–1 400  | 42–96   |
| greedy baseline                               | ~700–1 000  | 58–86   |
| expectimax (depth 1, 4 samples)               | ~10         | ~5 800  |
| MCTS (50 simulations)                         | ~1          | ~83 000 |

Single-game play is ~60× slower than batched self-play because the batched path
amortises one forward pass over 19 games; that is why training exists and
evaluation loops should use `NeuralAgent` only for spot checks.

### Where a training iteration spends time

20 iterations / 400 000 games, measured from `checkpoints/history.json`:

| stage                              | time         | share |
| ---------------------------------- | ------------ | ----- |
| self-play (simulation + inference) | 631 s        | 63 %  |
| gradient updates                   | 358 s        | 36 %  |
| evaluation on fixed sequences      | 6 s          | 1 %   |
| **total**                          | **16.6 min** |       |

The slow reference agents (expectimax, MCTS) are **not** part of the training
loop and cost nothing there. They are only used when explicitly requested
(`bench --agents expectimax --slow`), which is why they were dropped from the
default benchmark: at ~1 000× the cost of greedy they add no information that
points-per-round does not already give.

### Capacity study — is 128×2 (135 k params) enough?

Value-head regression against **exact clairvoyant labels**, measured on a
held-out split (`scripts/probe_capacity.py`):

| hidden × depth | params    | validation RMSE |
| -------------- | --------- | --------------- |
| 16 × 1         | 17 k      | 18.27           |
| 32 × 2         | 33 k      | 18.03           |
| 64 × 2         | 65 k      | 17.13           |
| **128 × 2**    | **136 k** | **15.79**       |
| 256 × 3        | 367 k     | 16.02           |

The curve flattens at 128×2; 256×3 is no better. Most parameters sit in the
input layer (`647 × hidden`), where the observation is largely redundant
one-hots, so parameter count was never the constraint.

### Exact endgame (`--endgame-limit`)

When few cells remain, the value head is replaced by the **exact** optimal action
values (`exact_tail.exact_action_values`), which is affordable in the tail:

| empty cells | clairvoyant | exact action values |
| ----------- | ----------- | ------------------- |
| 2           | 0.4 ms      | 3 ms                |
| 3           | 3.5 ms      | 14 ms               |
| 4           | 154 ms      | 192 ms              |

Measured effect on 1000 fresh rounds: `--endgame-limit 2` gives **+1.3 pts**
(102.0→103.3), `--endgame-limit 3` gives **+3.8 pts** (→105.9) but ~7× slower.
The endgame is where the value head's error concentrates (~11 pts of bias, 17 pts
RMSE at ≤3 empties, 33% of decisions sub-optimal), so exact tail play is a cheap,
provable improvement — superseded for *strength* by depth-2 search, but useful
when a guaranteed-optimal finish is wanted.

## 5. Saving and loading weights

Checkpoints are plain `torch.save` dictionaries containing the state dict **plus
the architecture**, so loading never needs the training config:

```python
{
  "state_dict": ...,
  "config": {"hidden": 128, "depth": 2, "input_size": 647},
  "best_score": 96.4425,
}
```

Both trainers write the same format to `--out`:

| file | written by | contents |
| --- | --- | --- |
| `best.pt` | `train` and `evolve` | best network so far (evolution also stores `name`, `generation`) |
| `history.json` | `train` | per-iteration losses, eval mean/std/percentiles, games/min, timings |
| `history.json` | `evolve` | per-generation best/mean/worst fitness, spread, and every individual's lineage (`origin`, `parents`) |

`best.pt` is overwritten **only** when the fixed-sequence fitness improves, so a
worse model can never replace a better one. Evolution additionally records which
individual won and who its parents were, so a lineage can be traced from
`history.json`.

```python
from takeiteasy.az.agent import NeuralAgent
agent = NeuralAgent.load("checkpoints/evolution/best.pt")            # lookahead on
agent = NeuralAgent.load("checkpoints/best.pt", lookahead=False)    # policy only
```

Evaluation always uses a **fixed** sequence set (`eval_seed`), so improvements
are not confounded by lucky draws.

## 6. Verification

```
pytest          # 150 tests, ~4 min
ruff check src tests scripts
```

Coverage that matters most:

- `test_max_score.py` — the **307** maximum, proven twice (exhaustive
  line-assignment enumeration + OR-Tools CP-SAT), including the count of 16
  optimal configurations;
- `test_exact_tail.py` — both exact solvers checked against brute force,
  including the bag-accounting edge cases;
- `test_batch.py` — the vectorised simulator must match the scalar engine on
  scores, line masks, observations and full games;
- `test_rules.py`, `test_env.py` — draw distribution, determinism, replay,
  illegal moves, Gymnasium conformance;
- `test_scoring.py`, `test_board.py`, `test_tiles.py` — geometry and scoring
  invariants, admissibility of the optimistic bound.

## 7. Known limitations

- **No proven optimum, but the ceiling is measured.** A full-game exact solve is
  intractable, but the *offline* optimum (perfect foresight of each 19-tile set)
  is solvable by CP-SAT: it averages **250** (min 235, max 273). Lower bound =
  the depth-2 + exact-endgame agent's **134.0**.
- **The strongest player is the depth-2 search + exact endgame**, at **134.0**
  (std 24.3, p10 108). A 50-simulation MCTS ties the one-ply net (~102.5), so
  search *method* was never the edge — search *depth* was.
- **Standard rules only.** Adjacency placement, sun/moon variants, Sunray
  scoring and the Daffodil/Nexus boards are not implemented.
- **Single round.** The official 4-round match is not modelled (it is just
  averaging four independent rounds, so it adds no information).
- **Value bootstrapping to a net-leaved search does not compound.** Fitting the
  value head to depth-2's own root values improved label RMSE (7.25 → 5.81) but
  *lowered* play (127.5 → 122.1), because those values inherit the net's bias.
  Only ground-truth (exact) labels should be distilled.

## 8. Next steps, in priority order

> Updated after measuring that the whole learned stack is capped at the one-ply
> search optimum (~103), and that a deeper *policy-guided* expectimax lifts the
> same net to **131**. The bottleneck is search depth + value accuracy, not
> evolution.

1. **Widen/shape the depth-2 search** — it already gives **+28 pts** and is the
   cheapest lever. Width 6 > width 4 > width 8 (prior pruning matters), and
   depth 3 adds little (131 vs 130) at 20× the cost, so tune around depth 2.
   Stacking the **exact endgame** (≤3 cells) adds a further ~1 pt to **134.0**.
2. **Distil ground-truth (exact) labels, not search labels** — bootstrapping the
   value head to a net-leaved search *hurt* (127.5 → 122.1). The right target is
   `optimal_value`/`clairvoyant_value` across depths 4–7, then re-deepen search.
   This is the only self-consistent way to make deeper search pay off.
3. **Improve the raw policy (longer evolution)** — optional: raise
   `--eval-games` so the +0.3-pt/generation signal clears the ~1.7-pt fitness
   noise, but this refines within the one-ply ceiling and will not reach 170.
4. **Precompute the upper bound on the eval set** — `measure_optimal_ceiling.py`
   already gives ~250; extend it to the exact 1000-round eval sequences to report
   the precise gap.
5. **Variants** — adjacency and Sunray scoring would make the game interactive
   and are the natural extension (`tiles.SUN_MOON` is intentionally left unset
   rather than guessed).

## 9. Repo map for new contributors

Start here, in this order: `board.py` → `tiles.py` → `scoring.py` → `game.py`
(these define the rules and are heavily tested), then `numpy_batch.py` (the fast
path used by training), then `az/selfplay.py` (the learning method), then
`az/trainer.py`.

Development helpers in `scripts/`: `measure_throughput.py` (engine speed),
`probe_capacity.py` (network size vs exact labels), `timing.py` (per-agent cost),
`measure_ceiling.py` (MCTS vs depth), `bench_search.py` (depth/width sweep),
`measure_optimal_ceiling.py` (CP-SAT offline optimum), `verify_search.py`
(depth/endgame scores), `bootstrap_value.py` (value bootstrapping experiment),
`distill_search.py` / `distill_exact.py` (distillation experiments).

## License

MIT.
