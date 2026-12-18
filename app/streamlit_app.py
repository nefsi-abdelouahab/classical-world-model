"""Streamlit demo: the real game and the game a model imagines, side by side.

    streamlit run app/streamlit_app.py

Pick a model, a ball speed and a game. The model gets one real state and imagines the rest on
its own, with the paddle moves really played; the page shows where its ball parts from the real
one.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Lets the page run from a fresh copy of the repository without `pip install -e .`.
sys.path.insert(0, str(ROOT / "src"))

from world_model import demo  # noqa: E402
from world_model.env import (  # noqa: E402
    BALL_X,
    BALL_Y,
    PADDLE_LEFT,
    PADDLE_RIGHT,
    PongConfig,
)
from world_model.rollout import MAIN_THRESHOLD  # noqa: E402

MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "raw" / "episodes.npz"
CONFIG = PongConfig()

LABELS = {
    "linear": "Linear regression",
    "knn": "k-NN",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "hybrid": "Hybrid (linear + LightGBM, E6)",
    "keep_velocity": "Keep velocity (rule, never bounces)",
    "neural": "Neural network (reference)",
}
REAL_COLOUR = "#1f4e79"
IMAGINED_COLOUR = "#e07b00"
FAIL_COLOUR = "#c0392b"
TRAIL = 25
DPI = 90
"""Low enough that the page can redraw both fields several times a second while playing."""
PLAY_STRIDE = 3


@st.cache_resource(show_spinner="Loading the model (training it first if it is missing)...")
def get_model(name: str):
    return demo.load_model(name, MODEL_DIR, DATA_PATH)


@st.cache_data
def get_game(seed: int, speed: float) -> demo.RealGame:
    return demo.play_real_game(seed, speed, CONFIG)


def draw_field(states: np.ndarray, step: int, colour: str, title: str, ghost=None):
    """One field: the ball with its recent trail and both paddles, after `step` steps."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)  # only the walls are drawn: the left and right ends are open
    ax.axhline(0, color="black", lw=2)
    ax.axhline(1, color="black", lw=2)
    half = CONFIG.paddle_height / 2
    state = states[step]
    for x, column in ((0.0, PADDLE_LEFT), (1.0, PADDLE_RIGHT)):
        ax.plot([x, x], [state[column] - half, state[column] + half], color="black", lw=6)
    if ghost is not None:
        ax.plot(ghost[BALL_X], ghost[BALL_Y], "o", ms=10, color=REAL_COLOUR, alpha=0.25)
    trail = states[max(0, step - TRAIL) : step + 1]
    ax.plot(trail[:, BALL_X], trail[:, BALL_Y], color=colour, lw=1.5, alpha=0.5)
    if demo.ball_is_on_field(state):
        ax.plot(state[BALL_X], state[BALL_Y], "o", ms=10, color=colour)
    else:
        ax.text(0.5, 0.5, "ball off the field", ha="center", va="center", color=colour)
    ax.set_title(title, color=colour, fontsize=11)
    fig.tight_layout()
    return fig


def draw_drift(result: demo.Imagination, step: int, threshold: float):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    steps = np.arange(1, len(result.drift) + 1)
    ax.plot(steps, result.drift, color=IMAGINED_COLOUR, lw=1.8, label="distance between the balls")
    ax.axhline(threshold, color=FAIL_COLOUR, ls="--", lw=1, label=f"threshold {threshold}")
    if result.horizon < len(result.drift):
        ax.axvline(result.horizon, color=FAIL_COLOUR, lw=1, alpha=0.6)
    if step > 0:
        ax.axvline(step, color="grey", lw=1, ls=":")
    ax.set_xlabel("imagined step")
    ax.set_ylabel("drift (field widths)")
    ax.set_ylim(0, max(threshold * 3, min(float(result.drift.max()) * 1.05, 1.5)))
    ax.set_xlim(0, len(result.drift))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def to_png(fig) -> bytes:
    """Render a figure ourselves: at a lower resolution than `st.pyplot` uses, it is fast enough
    to redraw several times a second while playing."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI)
    plt.close(fig)
    return buffer.getvalue()


def render(
    result: demo.Imagination, step: int, threshold: float, slots, with_drift: bool = True
) -> None:
    """Draw both fields after `step` steps, and the drift chart unless told not to (it is the
    slowest figure, so playback redraws it only at the end)."""
    real_slot, imagined_slot, drift_slot = slots
    # Lost from the horizon on: an imagined ball that later crosses the real one by chance has
    # not found it again.
    lost = step > result.horizon
    imagined_title = f"Imagined ({'lost the ball' if lost else 'on track'})"
    real_fig = draw_field(result.real, step, REAL_COLOUR, f"Real game, step {step}")
    imagined_fig = draw_field(
        result.imagined,
        step,
        FAIL_COLOUR if lost else IMAGINED_COLOUR,
        imagined_title,
        ghost=result.real[step],
    )
    real_slot.image(to_png(real_fig), width="stretch")
    imagined_slot.image(to_png(imagined_fig), width="stretch")
    if with_drift:
        drift_slot.image(to_png(draw_drift(result, step, threshold)), width="stretch")


st.set_page_config(page_title="Classical World Model", layout="wide")
st.title("Classical World Model: the real game and the imagined one")
st.write(
    "A model gets **one real state** of a Pong game and imagines the rest on its own: each "
    "prediction becomes its next input, with no physics. The paddles make the moves really "
    "played, so any difference between the two games comes from the model alone."
)

with st.sidebar:
    st.header("Settings")
    names = demo.available_models(MODEL_DIR)
    name = st.selectbox(
        "Model", names, index=names.index("lightgbm"), format_func=lambda n: LABELS[n]
    )
    low, high = CONFIG.train_speed_range
    speed = st.slider("Ball speed (field widths per step)", 0.010, 0.030, 0.015, 0.001, "%.3f")
    if speed > high:
        st.warning(
            f"Faster than any ball in training ({low:.3f} to {high:.3f}). This is experiment E3."
        )
    else:
        st.caption(f"Inside the training range ({low:.3f} to {high:.3f}).")
    seed = int(st.number_input("Game number (seed)", min_value=0, value=0, step=1))
    game = get_game(seed, speed)
    n_steps = len(game.actions)
    start = st.slider("Start from real step", 0, n_steps - 1, 0)
    steps = st.slider("Steps to imagine", 10, 300, 150, 10)
    st.caption(f"Drift threshold: {MAIN_THRESHOLD} (5 % of the field), as in every experiment.")

model, measured = get_model(name)
if not measured:
    st.warning(
        "The trained models and the recorded data are not in this copy of the project, so this "
        f"model was trained here on {demo.FALLBACK_EPISODES} episodes instead of 2,000. It is "
        "not the model the experiments measured, and it imagines less well."
    )

result = demo.imagine(model, game, start, steps, MAIN_THRESHOLD)
imagined_steps = len(result.drift)

c1, c2, c3 = st.columns(3)
if result.horizon < imagined_steps:
    c1.metric("Imagination horizon", f"{result.horizon} steps")
else:
    c1.metric("Imagination horizon", f"{imagined_steps}+ steps", help="Never lost the ball.")
c2.metric("Drift at the last step", f"{result.drift[-1]:.3f}")
c3.metric("Real game length", f"{n_steps} steps")
if imagined_steps < steps:
    st.info(
        f"The real game ends {imagined_steps} steps after the start, so the rollout stops there."
    )

step = st.slider("Show step", 0, imagined_steps, 0)
play = st.button("▶ Play from this step")

left, right = st.columns(2)
slots = (left.empty(), right.empty(), st.empty())
if play:
    render(result, step, MAIN_THRESHOLD, slots)
    for frame in range(step, imagined_steps + 1, PLAY_STRIDE):
        render(result, frame, MAIN_THRESHOLD, slots, with_drift=False)
        time.sleep(0.01)
    render(result, imagined_steps, MAIN_THRESHOLD, slots)
else:
    render(result, step, MAIN_THRESHOLD, slots)

with st.expander("How to read this page"):
    st.markdown(
        f"""
- **Left:** the real game. **Right:** the game the model imagines. The faint blue ball on the
  right is where the real ball is, so you can see the two part.
- The imagined title turns **red** from the first step where the imagined ball is more than
  {MAIN_THRESHOLD} from the real one: the **imagination horizon**. It stays red even if the two
  balls cross again later by chance.
- **Bottom:** the distance between the two balls after every imagined step. The red dashed line
  is the threshold; the red vertical line marks the horizon; the dotted line is the step shown.
- Things to try: raise the speed above {high:.3f} and compare LightGBM with linear regression or
  the hybrid (experiment E3); start a few steps before a paddle bounce and watch the imagined
  ball slow down (experiment E4).
"""
    )
