# Experiment plan

Every experiment uses the same recorded episodes, the same train/test split and the same error
threshold, so the models are compared fairly.

## The world

Defined in `src/world_model/env.py`.

- The field is normalised to `[0, 1]` on both axes; paddles sit on `x = 0` and `x = 1`.
- The ball moves in a straight line and reflects off walls and paddles without changing speed.
- The ball is served from the centre at a random angle within ±45° of horizontal.
- **An episode ends when the ball is missed.** The ball is never re-served, because a re-serve is
  a jump that no physics explains.
- **Ball speeds are split in two ranges.** Training data uses only `0.010 – 0.020` per step;
  `0.025 – 0.030` never appears in training and is reserved for experiment E3.

## Data

Recorded by `src/world_model/data.py`:

```bash
python -m world_model.data --episodes 2000 --seed 0 --out data/raw/episodes.npz
```

- **Policy.** Each paddle aims at the ball height plus Gaussian noise (std `0.05`). With a chance
  of `0.02` per step it starts a *lapse*: for about 15 steps (geometric length) it moves at random.
  Without lapses the paddles almost never miss, and the data would lack misses and odd states.
- **Rows.** One row per step: `state`, `action` (left move, right move), `next_state`. Models learn
  `next_state - state`.
- **Split.** 20 % of the **episodes** are held out for testing, chosen at random from the seed.
  Rows of one episode are never split between train and test.
- **Reproducible.** The seed drives separate random streams for the game, the policy and the
  split, so the file can be rebuilt exactly and is never committed.

The run with seed 0 gave 2,000 episodes and 997,283 rows. Episode length had a median of 418
steps (min 27, max 1,000), and 78.3 % of episodes ended with a miss. 400 episodes are held out
for testing.

## Main metric

**Imagination horizon:** the number of rollout steps before the predicted ball position drifts
further than a fixed threshold from the real one. Reported as a distribution over many starting
states, not a single number.

**Threshold:** `0.05`, that is 5 % of the field width. Results are also reported at other
thresholds, to check that the conclusions do not depend on this choice.

## Experiments

| # | Experiment | Question |
|---|---|---|
| E1 | Horizon per model | How far does each model imagine before drifting? |
| E2 | Training data size | Does more data extend the horizon, and where does it plateau? |
| E3 | Unseen ball speeds | How do models behave outside the speed range seen in training? |
| E4 | Collisions | How large are errors at wall and paddle bounces compared to free flight? |
| E5 | One step vs long rollout | Does the best single-step model also produce the longest rollout? |
| E6 | Fixes | Do more data near collisions, added noise or multi-step correction extend the horizon? |

## Models

- Linear regression
- k-Nearest Neighbors
- Random Forest
- Gradient Boosting (LightGBM)
- Small neural network (reference only)

## Single-step baseline

Trained and scored by `src/world_model/train.py` (`python -m world_model.train`) on the seed-0
data: 796,459 training rows, 200,824 test rows. Every model predicts `next_state - state` from
the state and both paddle moves. Errors are on the test episodes, in field units; the full table
is `results/single_step.csv`.

| Model | Ball position error, mean | median | 99th pct | max | Velocity RMSE | Fit time |
|---|---|---|---|---|---|---|
| Linear regression | 0.00049 | 0.00027 | 0.0081 | 0.038 | 0.0023 | 0.6 s |
| k-NN (k = 5) | 0.00097 | 0.00065 | 0.0079 | 0.036 | 0.0020 | 1.9 s |
| Random Forest | 0.00027 | 0.00014 | 0.0030 | 0.031 | 0.0011 | 29.6 s |
| LightGBM | 0.00010 | 0.00004 | 0.0020 | 0.029 | 0.0007 | 59.8 s |

On one step every model is far below the `0.05` horizon threshold, so this table cannot rank
the models on what matters. It shows where the rollout will be tested: the largest errors
(0.03 – 0.04) are rare, and the velocity errors, small as they are, are fed back at every
imagined step. Whether LightGBM's single-step lead survives a long rollout is experiment E5.

## Rollout and imagination horizon

Run by `src/world_model/rollout.py` (`python -m world_model.rollout`): 1,000 start states drawn
from the test episodes (seed 0), each imagined for 300 steps with the paddle moves really played.
A start state qualifies only if its episode lasts 300 more steps, so long rallies are
over-represented. Horizon = steps before the imagined ball is further than the threshold from
the real ball. `keep_velocity` is the rule-based baseline (the ball never bounces). Full tables:
`results/rollout_summary.csv`, `results/rollout_horizons.csv`; analysis in
`notebooks/03_rollout_horizon.ipynb`.

| Model | Median horizon at 0.02 | at 0.05 | at 0.1 | 25th – 75th pct at 0.05 |
|---|---|---|---|---|
| keep_velocity | 31 | 32 | 35 | 17 – 50 |
| Linear regression | 8 | 14 | 21 | 11 – 19 |
| k-NN | 26 | 41 | 54 | 24 – 59 |
| Random Forest | 40 | 52 | 66 | 33 – 76 |
| LightGBM | 51 | 71 | 99 | 45 – 103 |

At most 1.6 % of rollouts (LightGBM, threshold 0.1) never crossed the threshold within 300 steps.

## Findings

### E1 and E5, first answers (rollout above)

- LightGBM imagines furthest, then the Random Forest; linear regression is last at every
  threshold. k-NN beats the keep-velocity rule at 0.05 and 0.1 but not at 0.02.
- Linear regression drifts **before** the first real bounce in 79 % of rollouts: its small
  free-flight error accumulates. The trees survive the first bounce (Random Forest a median of
  14 steps past it, LightGBM 32), so for them the first bounce does not set the horizon.
- The single-step ranking does not predict the rollout ranking: k-NN has the worst single-step
  average but the third-longest horizon at 0.05.


### E4: what a bounce does to the imagined ball

Run by `src/world_model/bounces.py` (`python -m world_model.bounces`) on the test episodes and on
the same 1,000 rollouts as above. Tables: `results/bounce_single_step.csv`,
`results/bounce_rollout_distortion.csv`, `results/rollout_failure_causes.csv`; analysis in
`notebooks/04_bounce_errors.ipynb`. In the real game the ball's speed and path angle never
change, so any change in them is model error.

| Model | Speed bias after one paddle bounce | Median speed error in rollout, after 1 / 2 / 4+ imagined bounces | Rollouts ending with the ball going the right way |
|---|---|---|---|
| Linear regression | −8.6 % | 49 % / 55 % / 69 % (already 28 % before any) | 68.0 % |
| k-NN | −39.0 % | 69 % / 77 % / 78 % | 58.5 % |
| Random Forest | −29.3 % | 31 % / 41 % / 38 % | 95.1 % |
| LightGBM | −12.8 % | 12 % / 27 % / 48 % | 95.9 % |

- **A bounce distorts the speed, always as a slowdown.** In free flight the trees keep the speed
  within 1 %; after one paddle bounce every model predicts a slower ball.
- **Likely cause: averaging.** Near a paddle a model cannot always tell whether the bounce happens
  on this step or the next, and averaging `+v` with `−v` pulls the velocity toward zero. The
  bluntest averager (k-NN) slows the ball most.
- **In a rollout the slowdown accumulates** with every imagined bounce (LightGBM: 12 % after one,
  48 % after four or more).
- **This is what ends the trees' rollouts**, not a wrong direction: 95–96 % of their rollouts end
  with the imagined ball still going the right way.

### E2: training data size

Run by `src/world_model/data_size.py` (`python -m world_model.data_size`, about 30 minutes):
each model trained on 50, 100, 200, 400, 800 and 1,600 training episodes, nested (a bigger
subset only adds episodes), 3 random draws per size below 1,600, all scored on the same test
episodes and 1,000 rollout start states. Table: `results/data_size.csv`; analysis in
`notebooks/05_data_size.ipynb`. Values are means over the repeats.

| Model | Median horizon at 50 / 200 / 800 / 1,600 episodes | Speed bias at a paddle bounce, 50 → 1,600 episodes |
|---|---|---|
| Linear regression | 14.3 / 14.0 / 14.0 / 14.0 | −8.5 % → −8.6 % |
| k-NN | 21.7 / 32.7 / 38.3 / 41.0 | −20.2 % → −39.0 % |
| Random Forest | 28.0 / 43.0 / 49.7 / 52.0 | −29.3 % → −29.3 % (−40.8 % at 200) |
| LightGBM | 52.3 / 56.0 / 63.7 / 71.0 | −22.5 % → −12.8 % |

- **More data helps every model except linear regression**, whose limit is its form, not its data.
- **k-NN and the Random Forest show diminishing returns** (the Random Forest gains 9 steps from
  the first doubling, 2.3 from the last). **LightGBM shows no plateau**: its last doubling adds
  the most (+7.3 steps).
- **More data reduces the bounce slowdown for LightGBM only.** k-NN's slowdown grows with data,
  not yet explained; the Random Forest's has no clear trend.
- The 3 repeats agree within a few steps on the horizon, so the trends are not chance.

### E3: ball speeds never seen in training

Run by `src/world_model/speed_generalization.py` (`python -m world_model.speed_generalization`,
about 1.5 minutes): 1,000 new episodes (seed 1) with speeds spread over 0.010–0.030, scored by the
models trained on 0.010–0.020. Rollouts are 150 steps (faster balls end episodes sooner), from 250
start states per speed band. Because a faster ball travels further per step, rollouts are also
compared by **distance imagined** = horizon × speed. Tables: `results/speed_single_step.csv`,
`results/speed_rollouts.csv`; analysis in `notebooks/06_unseen_speeds.ipynb`.

| Model | Median horizon (steps), bands 0.010–0.015 / 0.015–0.020 / 0.020–0.025 / 0.025–0.030 | Median distance imagined | Lost before the first bounce |
|---|---|---|---|
| keep_velocity | 33 / 27 / 22 / 17 | 0.40 / 0.46 / 0.51 / 0.47 | (always, by design) |
| Linear regression | 14 / 13 / 13 / 11 | 0.17 / 0.23 / 0.28 / 0.29 | 80 / 78 / 70 / 61 % |
| k-NN | 46.5 / 29 / 12 / 6 | 0.56 / 0.50 / 0.27 / 0.16 | 8 / 8 / 59 / 78 % |
| Random Forest | 56 / 36 / 13 / 6 | 0.70 / 0.63 / 0.31 / 0.16 | 0 / 0 / 42 / 76 % |
| LightGBM | 70.5 / 57 / 21 / 7 | 0.89 / 0.97 / 0.44 / 0.19 | 0 / 0 / 27 / 69 % |

- **Trees and k-NN cannot extrapolate.** In free flight they level off near the fastest speed
  they saw, whatever the ball's real speed (k-NN and the Random Forest at about 0.020 per step,
  LightGBM at most about 0.024); their free-flight error grows
  from about 0.0001 to 0.006–0.008 in the fastest band. They keep the velocity numbers but
  under-move the position.
- **Linear regression extrapolates.** Its free-flight error barely changes (0.00029 → 0.00037),
  and in the fastest band it becomes the best learned model (11 steps against 6–7).
- **LightGBM loses its lead.** In the fastest band it falls from first to the level of k-NN and
  the Random Forest (7 steps against 6), behind linear regression (11), and in both unseen bands
  below the keep_velocity baseline.
- **Two different failure modes.** Inside the training range the trees fail at bounces (E4);
  outside it they fail in free flight, before the first bounce in 69–78 % of rollouts.

### E6: fixes

Run by `src/world_model/fixes.py` (`python -m world_model.fixes`, about 15 minutes): four fixes
applied to LightGBM, with the same settings, training episodes and 1,000 rollout start states as
notebook 03, against a plain LightGBM retrained the same way. They are also scored on the E3 speed
sweep. Tables: `results/fixes_single_step.csv`, `results/fixes_rollouts.csv`,
`results/fixes_speed_rollouts.csv`; analysis in `notebooks/07_fixes.ipynb`.

- `bounce_weight`: bounce and miss steps count 10 times in training.
- `noise`: a copy of the data with noise on the ball inputs (0.005 on position, 0.001 on
  velocity), while the targets stay the real next states.
- `dad` (Data as Demonstrator): two rounds of imagining the training episodes, pairing each
  imagined state (drift ≤ 0.1) with the real next state.
- `hybrid`: linear regression, plus a LightGBM fitted to its residuals.

Rejected on purpose: resetting the imagined speed after every step, which would hand the model a
law of physics instead of letting it learn one.

| Model | One-step ball error | Speed bias at a paddle bounce | Median horizon (0.05) | Difference from LightGBM, 95 % range | Horizon in the 0.020–0.025 / 0.025–0.030 bands |
|---|---|---|---|---|---|
| LightGBM | 0.000102 | −12.8 % | 71 | | 21 / 7 |
| bounce_weight | 0.000111 | −8.3 % | 70 | −4 to +3 | 20 / 7 |
| noise | 0.000395 | −23.0 % | 34 | −40 to −33 | 12 / 6 |
| dad | 0.002078 | −13.1 % | 19 | −55 to −48 | 11 / 5 |
| hybrid | 0.000061 | −12.1 % | 67 | −8 to −1 | **32 / 20** |

For reference, keep_velocity reaches 22 / 17 and linear regression 13 / 11 in those bands.

- **No fix extends the horizon on the main test.**
- **`noise` and `dad` hurt.** Their new rows contradict the game: the move they ask for differs
  from what the real game does from the same state by a median 44 % of the ball's speed for
  `noise`, and by more than a whole step for one `dad` row in ten. In a fully observed world, a
  state that is slightly off is another valid state, not an error to steer back from (most likely
  explanation, not tested further).
- **`hybrid` removes the speed ceiling.** In the fastest unseen band it nearly triples
  LightGBM's horizon (20 against 7) and is the only learned model above keep_velocity, at a cost
  of a few steps inside the training range.
- **`bounce_weight` is mixed.** It reduces the paddle slowdown on one step and gains 11.5 and 6
  steps in the two seen speed bands of the E3 episodes (95 % ranges above zero), but nothing on
  the main test. It is not an established improvement.

*All six experiments are done.*

## Neural-network reference

A point of comparison only, never the subject of the project. Run by `src/world_model/neural.py`
(`python -m world_model.neural --epochs 150`, about 13 minutes; needs `pip install -e
".[reference]"`), scored with the same start states and speed sweep as E6. Analysis in
`notebooks/08_neural_reference.ipynb`.

An MLP (8 → 128 → 128 → 6, ReLU) predicting `next_state - state` from standardised inputs and
targets. Adam, cosine learning rate, batches of 4,096, one fixed setting with no tuning, three
seeds. A first run of 30 epochs was still learning when the learning rate reached zero, so the
reference is the 150-epoch run; both are kept (`results/neural_e30_*.csv`,
`results/neural_e150_*.csv`).

| Model | One-step ball error | Speed bias at a paddle bounce | Median horizon (0.05) | Horizon in the 0.025–0.030 band |
|---|---|---|---|---|
| LightGBM | 0.000102 | −12.8 % | 71 | 7 |
| hybrid (E6) | 0.000061 | −12.1 % | 67 | 20 |
| Network, 150 epochs (3 seeds) | 0.00027–0.00032 | −16 % to −17 % | 39 / 39 / 39.5 | 19 / 19 / 19.5 |
| Network, 30 epochs (3 seeds) | 0.00052–0.00055 | −49 % to −55 % | 28 / 29 / 30 | 13–16 |

- **LightGBM clearly beats the reference network on the main test** (71 against 39 steps); the
  network lands between keep_velocity (32) and k-NN (41), and outlasts LightGBM on under one
  start in ten.
- **Training time mattered:** the 30-epoch network was half-trained, and reporting it alone
  would have flattered the classical models.
- **The network has no ceiling.** At 0.025–0.030 it moves the ball by about 98 % of its real
  speed in free flight (LightGBM about 75 %) and keeps 19 steps, level with the hybrid.
- **Limits:** one small untuned network, and its loss was still falling slowly (about 4 % between
  epochs 120 and 150). The result is "a small untuned network does not beat LightGBM here", not
  "classical models beat neural networks".

