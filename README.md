# Classical World Model

**Can a world model work without neural networks?**

This project trains classical machine learning models to learn how a simple game of Pong works,
then lets the game run inside the model's "imagination": each prediction becomes the input of the
next step, with no real physics involved.

World models are usually built with neural networks. Here we use linear regression, k-NN,
Random Forest and Gradient Boosting, and we look for the exact point where they break.

> **Core question:** how many steps can classical ML imagine the world before it falls apart,
> and what extends that horizon?

## Status

🚧 **In progress.** The environment, data, four classical models and the imagined rollout are done;
experiments E1 to E6, the neural-network reference and the interactive demo are done; the final
write-up of the findings comes next.

## How it works

1. **Game:** a minimal Pong environment written in Python.
2. **Data:** play many episodes and record `(state, action, next_state)`. The state holds the ball
   position, the ball velocity and both paddle positions.
3. **Models:** linear regression, k-NN, Random Forest and Gradient Boosting predict the *change* in
   state.
4. **Rollout:** each prediction is fed back as the next input (autoregressive imagination).
5. **Reference:** a small neural network is trained on the same data, as a point of comparison only.

The planned experiments are listed in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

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

Pong is a very simple world. The findings should not be generalized to complex environments
without further testing.

## License

[MIT](LICENSE)
