# Classical World Model

[![DOI](https://zenodo.org/badge/github/1495105981.svg)](https://doi.org/10.5281/zenodo.25400845)

**Can a world model work without neural networks?**

This project trains classical machine learning models to learn how a simple game of Pong works,
then lets the game run inside the model's "imagination": each prediction becomes the input of the
next step, with no real physics involved.

World models are usually built with neural networks. Here we use linear regression, k-NN,
Random Forest and Gradient Boosting, and we look for the exact point where they break.

> **Core question:** how many steps can classical ML imagine the world before it falls apart,
> and what extends that horizon?

## Status

✅ **Complete.** Environment, data, four classical models, rollout, experiments E1 to E6, a
neural-network reference and an interactive demo. Every number below comes from a run that can be
repeated from a seed.

## Answer in short

The full write-up is the report: [docs/report/report.pdf](docs/report/report.pdf).

- **LightGBM imagines furthest:** a median of **71 steps** before its ball is 5 % of the field
  away from the real one, against 32 for a rule that simply keeps the ball's velocity.
- **Bounces are where the models break,** not free flight. At every bounce they slow the ball a
  little, and the slowdown adds up until the imagined ball arrives late.
- **Outside the speeds seen in training the trees collapse** to about 7 steps. They cannot move a
  ball faster than the fastest one they saw. Linear regression, and a linear model corrected by
  LightGBM, hold up much better.
- **A small neural network does not beat LightGBM here** (39 steps). But, unlike the trees, it
  has no speed ceiling.

## How it works

1. **Game:** a minimal Pong environment written in Python.
2. **Data:** play many episodes and record `(state, action, next_state)`. The state holds the ball
   position, the ball velocity and both paddle positions.
3. **Models:** linear regression, k-NN, Random Forest and Gradient Boosting predict the *change* in
   state.
4. **Rollout:** each prediction is fed back as the next input (autoregressive imagination).
5. **Reference:** a small neural network is trained on the same data, as a point of comparison only.

The **imagination horizon** is the number of imagined steps before the imagined ball is further
than **0.05** (5 % of the field) from the real one. It is measured on 1,000 start states taken
from test episodes the models never saw, and reported as a distribution, not a single number.

## Findings

Full tables, settings and runtimes: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Each experiment
has a notebook that explains the analysis step by step.

![Real ball and imagined ball for each model](results/figures/rollout_example_paths.png)

*One rollout, 150 steps from the green dot. The black line is the real ball; the dashed line is
what each model imagines. Linear regression bends away in free flight. The trees and k-NN follow
the first bounce, then leave the real path at a slightly wrong angle before the next one.*

### How far each model imagines (E1, E5)

![Horizon distribution per model](results/figures/rollout_horizon_boxplot.png)

| Model | Median horizon (steps, threshold 0.05) | One-step ball error |
|---|---|---|
| keep_velocity (rule, never bounces) | 32 | |
| Linear regression | 14 | 0.00049 |
| k-NN | 41 | 0.00097 |
| Random Forest | 52 | 0.00027 |
| LightGBM | **71** | **0.00010** |

The order of the four models is the same at the thresholds 0.02 and 0.1 (at 0.02 k-NN falls
below the keep_velocity rule). One-step accuracy does not predict the order: k-NN has
the worst one-step error and the third-longest horizon.

### Why the rollouts end: bounces (E4)

In the real game the ball never changes speed, so any change is model error. After one paddle
bounce, every model predicts a slower ball (LightGBM −12.8 %, Random Forest −29.3 %, k-NN −39 %).
This is most likely the effect of averaging: near a paddle a model cannot always tell whether the
bounce happens on this step or the next, and the average of `+v` and `−v` is closer to zero. In a
rollout the slowdown adds up bounce after bounce. In 95–96 % of the trees' rollouts the imagined
ball is still going the right way when it is lost: its speed or angle is off, not its direction.

### More data (E2)

Trained on 50 to 1,600 episodes, with 3 repeats per size, every model gains except linear
regression, whose limit is its form, not its data. k-NN and the Random Forest level off.
LightGBM does not: its last doubling of the data added the most (+7.3 steps).

### Speeds never seen in training (E3)

![Horizon by ball speed](results/figures/speed_horizon.png)

The models were trained on speeds 0.010–0.020 (the white area). Above that, the trees and k-NN
level off near the fastest speed they saw (k-NN and the Random Forest at about 0.020 per step,
LightGBM at most about 0.024), so they fall behind the ball in free flight. In the
fastest band LightGBM keeps 7 steps, linear regression 11, and the keep_velocity rule 17.

### Fixes (E6)

| Fix, applied to LightGBM | Median horizon | Fastest unseen band |
|---|---|---|
| none | 71 | 7 |
| bounce steps weighted 10× | 70 | 7 |
| noise on the inputs | 34 | 6 |
| Data as Demonstrator | 19 | 5 |
| **hybrid**: linear regression + LightGBM on its mistakes | 67 | **20** |

No fix extends the horizon inside the training range. Noise and Data as Demonstrator hurt,
because the training rows they add ask for moves the real game does not make. The hybrid removes
the speed ceiling: in the fastest band it nearly triples LightGBM's horizon, and it is the only
learned model above the keep_velocity rule there. Resetting the imagined speed after every step
was rejected on purpose, because it would hand the model a law of physics instead of letting it
learn one.

### A neural-network reference

A small network (two hidden layers of 128, one fixed setting, 3 seeds, 150 epochs) reaches a
median of 39 steps, between k-NN and the keep_velocity rule. It outlasts LightGBM on fewer than
one start in ten. In the fastest unseen band it keeps 19 steps, level with the hybrid. A first
run of 30 epochs was clearly under-trained (about 29 steps), and both runs are reported.

### Notebooks

| Notebook | What it shows |
|---|---|
| [01_data_exploration](notebooks/01_data_exploration.ipynb) | The game, the recorded data, and the design decisions it led to |
| [02_single_step_models](notebooks/02_single_step_models.ipynb) | The four models on one step, by event |
| [03_rollout_horizon](notebooks/03_rollout_horizon.ipynb) | The rollout and the horizon (E1, E5) |
| [04_bounce_errors](notebooks/04_bounce_errors.ipynb) | What a bounce does to the imagined ball (E4) |
| [05_data_size](notebooks/05_data_size.ipynb) | More training data (E2) |
| [06_unseen_speeds](notebooks/06_unseen_speeds.ipynb) | Speeds never seen in training (E3) |
| [07_fixes](notebooks/07_fixes.ipynb) | Four fixes (E6) |
| [08_neural_reference](notebooks/08_neural_reference.ipynb) | The neural-network reference |

## Project structure

```
classical-world-model/
├── src/world_model/       # library code: environment, data collection, models, rollout, metrics
├── notebooks/             # exploration and figures
├── app/                   # Streamlit demo: real game vs imagined game, side by side
├── tests/                 # unit tests
├── data/
│   ├── raw/               # recorded episodes (not committed)
│   └── processed/         # training tables (not committed)
├── results/
│   └── figures/           # plots kept for the README and the write-up
└── docs/                  # experiment plan and findings
```

## Getting started

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"          # core + tests and linting
pip install -e ".[reference]"    # optional: PyTorch, for the neural-network reference
```

### Open the notebooks

The notebooks run on a Jupyter kernel named `classical-world-model`, which points at the
project's environment. Register it once per machine, with the environment active:

```bash
python -m ipykernel install --user --name classical-world-model --display-name "Python (classical-world-model)"
```

Then pick **Python (classical-world-model)** as the kernel. Without it, a notebook may start on
another Python and fail with `No module named 'world_model'`.

### Run the demo

```bash
streamlit run app/streamlit_app.py
```

The page shows the real game and the game a model imagines, side by side, and where the two
balls part. Pick a model, a ball speed (above 0.020 the models never saw it) and a game.

It uses the trained models in `models/`. To get exactly the models the experiments measured,
record the data and train them first:

```bash
python -m world_model.data --episodes 2000 --seed 0
python -m world_model.train
python -m world_model.neural --epochs 150   # optional, needs the reference extra
```

Without them (a fresh copy, for instance) the page trains each classical model on a smaller
dataset the first time it is picked, and says that this is not the measured model. The hybrid
model from E6 is trained the first time it is picked either way (about two minutes).

## Tech stack

| Purpose | Tools |
|---|---|
| Simulation and data | NumPy, pandas |
| Classical models | scikit-learn, LightGBM |
| Neural reference | PyTorch (optional) |
| Visualization | Matplotlib, Pygame, Streamlit |
| Quality | pytest, Ruff |

## Limitations

- **Pong is a very simple world**, fully observed and deterministic. The findings should not be
  generalized to complex environments without further testing.
- **One recording policy.** All data comes from paddles that follow the ball with some randomness.
  Other ways of playing could change what the models see near the paddles.
- **The models were not tuned.** Each one has one fixed setting, chosen once, so that the
  comparison stays fair. Tuning could move individual results.
- **The neural reference is small and untuned,** and its loss was still falling slowly. The result
  is "a small untuned network does not beat LightGBM here", not "classical models beat neural
  networks".
- **The horizon depends on the threshold.** The ranking was checked at 0.02, 0.05 and 0.1, but the
  number of steps changes with it.

## License

[MIT](LICENSE)
