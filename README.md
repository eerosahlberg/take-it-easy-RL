# Take It Easy — engine, RL environment and a trained agent

A faithful, test-verified implementation of Peter Burley's _Take It Easy_ (1983),
plus a self-play training stack that learns to play it well.

**Current status: working end to end.** The best agent is the **relational graph
net** `checkpoints/relational_long/best.pt` (`--arch relational`) played with
**depth-2 width-14 expectimax + exact endgame (`--endgame-limit 3`)**: **~155
points/round** (std ~30, p10 ~126), **winning 70 % of 4-round matches** against the
previous best (`quantile_curriculum`, ~144) and **90 %** against the baseline
(`evolution_v2`, ~131); greedy scores ~85 and random ~11. The flat-MLP line
plateaued at ~144; everything below is the incremental history of how we got here,
including the negative results that pointed at the relational prior as the fix.

Two things turned out to be **dead ends** (measured, not guessed — see §8): deeper
search is impractical (~90 s/game at depth-3) and the net is not capacity-limited
(training loss is flat while play improves), and **risk-adjusting at play time
*loses* paired matches** — because every player faces the same draws, per-round
variance largely cancels and only the *mean* decides the match.

```
pip install -e ".[train,dev]"

# 1. relational graph net: distributional value + risk curriculum, from scratch
python -m takeiteasy train --iterations 18 --games 6000 --arch relational \
    --hidden 48 --depth 3 --n-quantiles 5 --value-loss quantile \
    --risk 0.8 --risk-start 0.2 --out checkpoints/relational

# 2. train longer, warm-started (this is the champion; width-14 is the play point)
python -m takeiteasy train --iterations 30 --games 6000 --lr 5e-4 --arch relational \
    --hidden 48 --depth 3 --n-quantiles 5 --value-loss quantile \
    --risk 0.8 --risk-start 0.2 --init-from checkpoints/relational/best.pt \
    --out checkpoints/relational_long

# 3. measure and play
python -m takeiteasy match --checkpoint checkpoints/relational_long/best.pt \
    --search-depth 2 --search-width 14 --endgame-limit 3 --rounds 4
python -m takeiteasy bench --checkpoint checkpoints/relational_long/best.pt \
    --search-depth 2 --search-width 14 --endgame-limit 3
python -m takeiteasy play  --hints              # play yourself
pytest                                          # full suite
```

```
pip install -e ".[train,dev]"

# 1. distributional value head + expert iteration (seeds the stack)
python -m takeiteasy train --iterations 12 --games 20000 \
    --n-quantiles 5 --value-loss quantile \
    --init-from checkpoints/evolution_v2/best.pt --out checkpoints/quantile

# 2. risk curriculum: learn the mean, then anneal toward the robust lower tail
python -m takeiteasy train --iterations 16 --games 20000 --lr 3e-4 \
    --n-quantiles 5 --value-loss quantile --risk 0.8 --risk-start 0.2 \
    --init-from checkpoints/quantile_risk/best.pt --out checkpoints/quantile_curriculum

# 3. measure and play (points/round and match win-rates)
python -m takeiteasy match    --checkpoint checkpoints/quantile_curriculum/best.pt \
    --search-depth 2 --search-width 6 --rounds 4
python -m takeiteasy bench    --checkpoint checkpoints/quantile_curriculum/best.pt \
    --search-depth 2 --search-width 6
python -m takeiteasy play     --hints           # play yourself
pytest                                          # full suite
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

| module                  | purpose                                                                                          |
| ----------------------- | ------------------------------------------------------------------------------------------------ |
| `board.py`              | 19-cell axial geometry, 15 lines, adjacency, padding tables                                      |
| `tiles.py`              | the 27 tiles and index maps                                                                      |
| `scoring.py`            | line feasibility masks, scoring, `ScoreTracker` (incremental)                                    |
| `game.py`               | `GameState`: draws, action mask, observation encoding (647 floats)                               |
| `env.py`                | Gymnasium environment (`TakeItEasyEnv`), sparse reward = board score                             |
| `numpy_batch.py`        | **vectorised batch simulator** — the workhorse for training                                      |
| `render.py`             | ASCII board and per-line score breakdown                                                         |
| `baselines/`            | `random`, `greedy`, `expectimax`, `mcts`, `exact_tail`                                           |
| `az/`                   | `net` (MLP **and** relational graph net, optional **distributional** quantile head), `selfplay`, **`search`** (expectimax), `trainer`, `evolution`, `agent` |
| `eval/`                | `benchmark` (points/round, CI, head-to-head), **`match`** (match win rate / consistency), `elo`, **`visualize`** (score-distribution and training-curve reports) |
| `league.py`             | shared-draw round-robin with Elo                                                                 |
| `cli.py`, `__main__.py` | `play` / `bench` / `train` / **`evolve`** / `league` / **`match`** commands                      |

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

All numbers on this laptop CPU, 4 threads (per-game play uses 1 thread — tiny
batches are ~50× slower under torch's default thread pool).

This section is the **chronological log** of the stack: each subsection is a
milestone, and later ones supersede earlier ones. For the numbers that matter
today jump to **"Winning matches, not just points"** (the current best agent);
the earlier tables are kept because the *negative* results are as useful as the
positive ones. The headline history: one-ply lookahead caps near **103**, deep
policy-guided expectimax lifts it to **131**, a distributional value head to
**~139**, risk-aware training to **~144**, and finally the **relational prior with
width-14 search to ~154**.

### Early stack — one-ply and depth-2 (seed 424242, historical)

| agent                          | points/round | std  | p10 | max | s/game |
| ------------------------------ | ------------ | ---- | --- | --- | ------ |
| random                         | ~11          | 15   | 0   | 89  | —      |
| greedy (1-ply heuristic)       | 86.5         | 40.9 | 33  | 224 | —      |
| sequential `train`             | 93.2         | 26.7 | 58  | 190 | —      |
| evolutionary `evolve`          | 100.8–102.8  | 28   | 66  | 207 | —      |
| + depth-2 expectimax (w=4)     | 127.0        | 27.6 | 91  | 203 | 0.36   |
| + depth-2 expectimax (w=6)     | 130.9        | 26.6 | 97  | 209 | 0.43   |
| + depth-3 (4 sampled draws)    | ~131         | 26   | 92  | 177 | ~10    |

Depth-2 is _cheaper_ per game than the one-ply agent because it batches every
candidate board into a few forward passes, while the one-ply agent runs 19
sequential forward passes through the scalar game loop.

### Evolution progress (warm-started, 18 generations, ~8 min)

```
gen  1  best  95.36        gen 10  best  99.09
gen  5  best  95.36        gen 13  best 100.82
gen  7  best  95.70        gen 18  best 101.59
```

The elite set means the reported best never regresses; the population mean rises
from 89 to 101, i.e. most individuals end up near the champion.

Cold-started evolution (random founders) reached only **72.3** in 15 generations
and ~180k games — evolution is a strong _refiner_, not a cheap _starter_. Run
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

| method                                      | points/round |
| ------------------------------------------- | ------------ |
| net, one-ply lookahead (k=4)                | 102.8        |
| net, one-ply over **all 19** cells (k=19)   | 98.3         |
| 50-simulation MCTS (~4–6 plies)             | 102.5        |
| exact optimal play (offline, not reachable) | ≈285 bound   |

The fact that a 4–6-ply MCTS ties a 1-ply net means the _value function_ was
never the bottleneck — the **search depth** was. Ranking all 19 cells _hurts_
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

| depth | width | endgame  | points/round | std  | p10 | s/game |
| ----- | ----- | -------- | ------------ | ---- | --- | ------ |
| 1     | 4     | –        | 103.4        | 28.2 | 67  | 1.31   |
| 2     | 4     | –        | 127.0        | 27.6 | 91  | 0.36   |
| 2     | 6     | –        | 130.9        | 26.6 | 97  | 0.43   |
| 2     | 6     | ≤3 exact | **134.0**    | 24.3 | 108 | 0.5    |
| 3     | 4     | –        | ~131         | 26   | 92  | ~10    |

Gains are **sublinear** in depth (102 → 127 → 131), so depth-2 (width 4–6) is the
sweet spot: nearly all of the benefit at a fraction of the cost. Beyond that,
the value head's error — not tree depth — becomes binding again. Stacking the
**exact endgame** on top (solve the last ≤3 moves optimally) nudges it further to
**134.0** with no measurable slowdown, and lowers the spread (std 26.6 → 24.3,
p10 97 → 108).

### Winning matches, not just points: distributional value + risk

Points vary from round to round, and a match is several rounds summed, so the
thing that actually wins is **consistency**, not a greedy mean. The scalar value
head throws the outcome distribution away; the fix is a **distributional value
head** that predicts `n` quantiles of the final-score distribution and is trained
with the pinball (quantile) loss against the realised score
(`--n-quantiles 5 --value-loss quantile`). It costs one extra output row and, at
play time, lets the search optimise a **risk-adjusted** value:

```
V_risk = mean + risk · (mean of the lowest quantiles − mean)     # risk > 0 = conservative
```

`risk = 0` is exactly the old mean behaviour; `risk > 0` moves toward the lower
tail (a CVaR-like score), buying consistency. The knob is plumbed through
`SelfPlayConfig`, `SearchConfig` and `NeuralAgent(risk=...)`.

Warm-starting from `evolution_v2/best.pt` and fine-tuning 12 iterations with the
quantile loss (`checkpoints/quantile/best.pt`), on **fresh** draws:

| agent                              | rounds mean | std  | p10  | match win vs evo_v2 |
| ---------------------------------- | ----------- | ---- | ---- | ------------------- |
| greedy                             | 84.9        | 39.8 | 38   | —                   |
| `evolution_v2` net (1-ply)         | 103.0       | 27.3 | 69   | —                   |
| **quantile net (1-ply)**           | **111.2**   | 26.9 | 75   | 62.7 %              |

The **bigger** lever is training with the risk objective in the loop, not only at
play time: fine-tuning from `quantile/best.pt` with `--risk 0.5` in self-play
(`checkpoints/quantile_risk/best.pt`) makes the *policy targets* prefer robust
placements, so the backbone itself becomes more consistent; a **risk curriculum**
(anneal `risk` 0.2 → 0.8 over 16 iterations via `--risk-start`,
`checkpoints/quantile_curriculum/best.pt`) adds a little more. Depth-2 width-6,
**fresh** draws, seed 2024 (200 rounds):

| agent (depth-2 w6)                        | rounds mean / std / p10 | match mean / std | match win vs evo_v2 |
| ----------------------------------------- | ----------------------- | ---------------- | ------------------- |
| `evolution_v2` (ref, scalar)              | 131.3 / 25.4 / 97       | 525.1 / 47.0     | —                   |
| quantile, mean-trained, `r = 0`           | 140.8 / 27.2 / 104      | 563.0 / 53.7     | 70 %                |
| quantile, risk-trained, `r = 0`           | 143.0 / 25.7 / 107      | 571.8 / 53.4     | 72 %                |
| **quantile, curriculum, `r = 0`**         | **144.3 / 25.5 / 111**  | **577.3 / 49.9** | **78 %**            |
| quantile, curriculum, `r = 0.5`           | 143.8 / **24.3** / **114** | 575.3 / **47.5** | **78 %**            |

So the stack is: distributional head **+8** (one-ply 111 vs 103), risk-aware
**training** another **+5**, and the curriculum a further **+1–2** with a better
worst case; the champion now wins **~4 of every 5 matches** against the previous
best. A second seed (777) gives the same ordering (ref 132.6, mean-trained 138.1,
risk-trained 142.7).

Notably the risk-trained net then makes the **exact endgame redundant** (adding
`--endgame-limit 3` changes the mean by +0.1 and is a statistical tie) — training
for consistency improved the tail, which is exactly what the exact solver was
compensating for.

**Risk propagation through the tree** (`search.py`, on by default when the net is
distributional and `risk ≠ 0`): the scalar search collapses every leaf to one
number, so the chance-node averaging washes the tail out; the distributional path
carries the leaf *quantile vectors* up the tree and applies the risk blend where
decisions are made. It measurably helps the *mean-trained* net (worst-match
p10-margin −66 → −31); once the net is risk-trained, playing at `r = 0` is better
still.

**Search is saturated at depth-2 width-6.** Sweeping on the champion: width
`6 > 10 > 14` — wider search *hurts*, because the policy prior (not the clock) is
the pruning bottleneck — and depth-3 with 4 sampled draws adds only +1.9 mean at
**~23× the cost** for a 50/50 match against depth-2. The remaining headroom is the
**policy prior**, not depth or width.

**But distilling the search into the prior also fails (negative result).**
`scripts/policy_improvement.py` labels self-play states with the soft policy of a
*wider/deeper* search (`batched_root_values`, vectorised) and fine-tunes **only the
policy head** — the exact AlphaZero move, minus the depth increase. On the
champion, depth-2 width-6 play gets **worse** (146.1 → 141.9) and width-10 barely
budges (139.1 → 140.8, still below width-6). This mirrors the older one-ply
distillation failure (101.5 → 101.1): forcing the prior to imitate the search's
own choices narrows it, so the search loses candidates it used to keep. The prior
is the bottleneck, but imitation is not the fix. (Reported with `tie-match` /
`scripts/bench_risk.py`; match = 4 rounds summed.)

### Relational prior: fixing the bottleneck by changing the prior, not fitting it

The flat MLP sees 647 numbers and has to *rediscover* the board's wiring from
scratch. The alternative (`RelationalPolicyValueNet`, `--arch relational`) reshapes
the observation into its structure and runs a small **bipartite graph network**:
the 19 cells and 15 lines exchange mean-aggregated messages for a few rounds, so
each cell ends up summarizing what placing there would do to its three lines. The
value head pools the cell/line/global embeddings; the prior scores each cell.

Trained **from scratch under the identical budget** (18 iterations × 6 000 games =
108 k games, distributional + risk curriculum) against a matched MLP:

| net (same 108 k-game budget)         | params | one-ply | w6 | w10 | w12 | w14 |
| ------------------------------------ | ------ | ------- | -- | --- | --- | --- |
| matched MLP                          | 136 k  | 88.4    | 118.1 | — | — | — |
| **relational**                       | **11 k** | **109.2** | 125.9 | 139.0 | 146.7 | **149.0** |
| champion (heavily trained MLP, ref)  | 136 k  | 115.4   | 146.2 | 140.6 | — | — |

Two things stand out:

* **It learns far faster per game** — +21 one-ply at a twelfth of the parameters.
* **Wider search *helps* it** (`w6 < w8 < w12 < w14`; w14 beats w8 67 % of matches),
  the exact opposite of the MLP prior (`w6 > w10 > w14`). This is direct evidence
  that the bottleneck really was prior *coverage*: a structure-aware prior ranks
  the lower-priority cells well enough that expanding more of them stops hurting.

**Train it longer and the relational net becomes the strongest agent.** Continuing
the same net, warm-started, for 30 more iterations (`checkpoints/relational_long`,
one-ply **128.2** vs the champion MLP's 115.4) and sweeping the play width on a
fresh seed:

| width (depth-2) | w6 | w10 | w14 | w18 | w22 |
| --------------- | -- | --- | --- | --- | --- |
| mean            | 148.6 | 148.7 | **156.0** | 155.3 | 155.3 |

Width 14 is the peak (w18+ stops changing — it has reached all cells). Head-to-head
on a shared set (80 fresh rounds, seed 2024):

| agent                              | mean | std | p10 | match win vs prev champion |
| ---------------------------------- | ---- | --- | --- | -------------------------- |
| `quantile_curriculum` (prev best)  | 146.1 | 23.7 | 116 | — |
| `evolution_v2` (baseline)          | 131.6 | 25.6 | 91 | — |
| **`relational_long`, width-14**    | **153.8** | 29.4 | **120** | **70 %** (90 % vs baseline) |

Caveats: still higher variance (std ~29) and the wide search is slow (~5–8 s/game
single-threaded). What does **not** help, now measured: play-time `risk` (its
lower-tail tightening is *exactly* offset by a lower mean, so it loses paired
matches — see §7), deeper search (depth-3 ~90 s/game, and even at matched width
depth-3 does not beat depth-2), more capacity (training loss is flat), learned
**attention** over lines (`--arch relational_attn` — trains *slower* than fixed
mean aggregation, one-ply 70.1 vs 81.9 at iteration 6), and **widening/softening
the self-play policy target** to cover the top-14 cells the search expands
(`--max-candidates 14 --policy-temperature 12`, fine-tuned from the champion:
−4 pts/round at depth-2 width-14, and one-ply falls 129 → 126 over 3 iterations).
One free win remains: the **exact endgame** (`--endgame-limit 3`) adds **+1 pt**
and lifts p10 120 → 126 at no measurable slowdown. The relational prior is still
the clear best, and it *wants* width where the MLP did not.

### Quantile calibration (and why refitting the value head *hurts*)

`scripts/quantile_calibration.py` pairs every visited state with its realised
score and shows the value head is *under-fit*: bias ≈ −20, RMSE ≈ 34 (worse than
the constant predictor). The tempting fix — refit the head on its own data to
convergence (bias → 0, RMSE → 23) — makes play **worse** (one-ply 111 → 101), the
same self-reference trap as value bootstrapping below. The value head is useful
only as a **within-decision comparator**, trained inside the lookahead loop; its
*absolute* calibration is irrelevant and even harmful to chase. This is why the
gains come from the training objective and the search, not from fitting the value
head harder.

### The ceiling is ~250, so the target is reachable

`scripts/measure_optimal_ceiling.py` solves, with CP-SAT, the best assignment of
one 19-tile set to the board — the score a **clairvoyant** player gets with
perfect foresight. Over 25 random sets: **mean 250, min 235, max 273, p10 237**.
So a target of ~170 sits at ~68% of the physical ceiling: demanding but not
impossible, and squarely in the gap between the depth-2 agent (131) and the
offline optimum (250).

### Value bootstrapping does _not_ compound (negative result)

It is tempting to make the value head predict the depth-2 search's root values
(`root_value_target`) and then play 1-ply. Measured: the value head's RMSE on
those labels fell 7.25 → 5.81, but **depth-2 play got worse (127.5 → 122.1)**.
The reason is self-reference: the depth-2 search's values are themselves shaped
by the net's one-ply lookahead, so fitting to them bakes the net's own bias back
in and inflates the absolute scale. The lesson is that bootstrapping must use
**ground-truth** labels (the exact solver), not a search that leans on the same
net.

### Why `evolve` plateaus at ~103

Evolution searches over _weights_ for a network used inside a **fixed one-ply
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
provable improvement — superseded for _strength_ by depth-2 search, but useful
when a guaranteed-optimal finish is wanted. On the relational champion the search
already covers most of the gap, so the residual gain is small but still free:
`--endgame-limit 3` at depth-2 width-14 gives **+1 pt** (154.1→155.0) and p10
120 → 126, and it saturates there (limit 4 is a tie, limit 6 is ~5× slower).

## 5. Saving and loading weights

Checkpoints are plain `torch.save` dictionaries containing the state dict **plus
the architecture**, so loading never needs the training config:

```python
{
  "state_dict": ...,
  "config": {"hidden": 128, "depth": 2, "input_size": 647, "n_quantiles": 5},
  "best_score": 96.4425,
}
```

`n_quantiles` is omitted for scalar checkpoints (defaults to 1), so older
checkpoints still load unchanged.

Both trainers write the same format to `--out`:

| file           | written by           | contents                                                                                             |
| -------------- | -------------------- | ---------------------------------------------------------------------------------------------------- |
| `best.pt`      | `train` and `evolve` | best network so far (evolution also stores `name`, `generation`)                                     |
| `history.json` | `train`              | per-iteration losses, eval mean/std/percentiles, games/min, timings                                  |
| `history.json` | `evolve`             | per-generation best/mean/worst fitness, spread, and every individual's lineage (`origin`, `parents`) |

`best.pt` is overwritten **only** when the fixed-sequence fitness improves, so a
worse model can never replace a better one. Evolution additionally records which
individual won and who its parents were, so a lineage can be traced from
`history.json`.

```python
from takeiteasy.az.agent import NeuralAgent
agent = NeuralAgent.load("checkpoints/evolution_v2/best.pt")             # lookahead on
agent = NeuralAgent.load("checkpoints/best.pt", lookahead=False)        # policy only
agent = NeuralAgent.load("checkpoints/quantile_curriculum/best.pt",     # champion
                         search_depth=2, search_width=6, risk=0.0)
```

Evaluation always uses a **fixed** sequence set (`eval_seed`), so improvements
are not confounded by lucky draws.

## 6. Verification

```
pytest          # full suite (a few minutes)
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

- **No proven optimum.** A full-game exact solve is intractable; the _offline_
  clairvoyant optimum (perfect foresight of each 19-tile set) averages **250**
  (min 235, max 273). The current lower bound is the relational champion's **~155**
  at depth-2 width-14 + exact endgame.
- **The value head is a comparator, not a calibrated predictor** (see "Quantile
  calibration"). Refitting it to predict outcomes accurately — or bootstrapping it
  to a net-leaved search (RMSE 7.25 → 5.81 but play 127.5 → **122.1**) — *lowers*
  strength. Gains come from the training objective and the search, not from
  fitting the head harder.
- **The search, not the net, is near-saturated.** Depth-2 width-14 beats one-ply by
  ~30 pts; width stops helping past 14 (w18/w22 are ties) and depth-3 does not beat
  depth-2 even at matched width (143.6 vs 142.4 at w4, and far below w14) — for ~8×
  the cost. The backbone is **not** the limit either: training value/policy loss is
  flat (~0.025 / ~1.2) across 30 iterations while play keeps rising, a larger
  **attention** unit trains *slower* than fixed mean aggregation at equal budget,
  and widening the self-play policy target to cover the searched cells *lowers* the
  mean (−4/round at w14). The value head's **ranking** is the binding constraint,
  but it resists every attempt to strengthen it (refit, bootstrap, distil, widen) —
  those change *how* it fits, and each change trades mean for smoothness.
- **Consistency does not win paired matches.** Because every player faces the
  *same* draw stream, per-round variance largely cancels in the paired difference
  and the **mean decides**; risk-adjusting at play time tightens the tail (std
  31 → 23, p10 120 → 128) but the head-to-head margin is *exactly* its mean deficit
  (−1.7/round → −6.9/match, 30 % win). Only raising the *mean* helps.
- **Standard rules only.** Adjacency placement, sun/moon variants, Sunray
  scoring and the Daffodil/Nexus boards are not implemented.
- **CPU only, single-agent.** Training and play are single-process; the game has
  no interaction, so "match play" is a paired comparison of scores on the same
  draw stream (`tie-match` / `eval/match.py`), not a search over opponents.

## 8. Next steps, in priority order

> The relational prior + depth-2 width-14 + exact endgame is the champion (~155),
> and it now beats the old MLP champion ~70 % of matches. The cheap knobs are
> **exhausted**. Explicitly ruled out this round: deeper search (impractical *and*
> no gain even when made cheap), more capacity (loss is flat), richer message
> passing (attention trains slower), wider/softer policy targets (−4 pts at w14),
> and play-time risk (loses paired matches). The binding constraint is the **value
> head's ranking**, and every attempt to improve it by fitting harder (refit,
> bootstrap, distil, widen) has backfired — so the remaining work is about
> **data/targets and evidence**, and it should be gated on paired match win-rate.

1. **Depth-2 self-play targets — the last untested target idea, and the risky one.**
   Train the net to predict *the search it actually deploys* (depth-2 at a cheap
   width) rather than the one-ply move. Value bootstrapping and policy distillation
   both regressed, so this must be validated by paired match win-rate, not one-ply
   mean, and may well fail the same way — but it is the only route left that changes
   the *target* rather than the fit.
2. **Match-aware selection, as the tuning signal.** We added `eval/match.py` but
   still pick widths/checkpoints by one-ply mean. Selecting by **paired match
   win-rate** is the objective and is free to adopt (the width and endgame choices
   above were already validated this way).
3. **Cheaper, better search (engineering).** Vectorising the node assembly and a
   sampled root cut depth-3 ~8× (92 → 12 s/game) — extending that (a batched leaf
   value, no Python tree walk) would speed up every sweep even if depth itself stays
   flat.
4. **Harden the evidence.** A multi-seed regression over a checkpoint league
   (greedy / `evolution_v2` / MLP champion / relational) so wins are measured
   across seeds and opponents, not one seed.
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
`distill_search.py` / `distill_exact.py` (distillation experiments),
`quantile_calibration.py` (value-head reliability),
`policy_improvement.py` (search-target policy distillation),
`bench_risk.py` (risk / match-consistency sweep over checkpoints), and
`bench_width.py` (search-width curve for a checkpoint).

### Visualising performance

`tie-visualize` (or `python -m takeiteasy visualize`) compares any mix of
checkpoints and the `random`/`greedy` baselines on shared draws and writes two
reports: a static multi-panel figure (per-round score distributions, the score
CDF, a box plot, match totals, a head-to-head win-rate matrix and a summary
table) and a single self-contained interactive HTML file with the same charts
plus training-progress curves. It shares one data-collection path with the
benchmark harness, so every agent sees identical draws.

```
# distributions for the champion vs baselines, plus the champion's learning curve
python -m takeiteasy visualize --agents random,greedy \
    --checkpoints checkpoints/relational_long/best.pt \
    --episodes 200 --rounds 4 --search-depth 2 --search-width 14 --endgame-limit 3 \
    --history checkpoints/relational_long/history.json --out viz/performance
```

The static report needs the `viz` extra (`pip install -e ".[viz]"`); the HTML
file has no dependencies (it loads Plotly from a CDN, so it needs a browser with
internet to view).

## License

MIT.
