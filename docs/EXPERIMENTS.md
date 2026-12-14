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

## Findings

*To be filled in as experiments complete.*
