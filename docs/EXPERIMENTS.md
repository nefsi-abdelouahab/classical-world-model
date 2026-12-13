# Experiment plan

Every experiment uses the same recorded episodes, the same train/test split and the same error
threshold, so the models are compared fairly.

## Main metric

**Imagination horizon:** the number of rollout steps before the predicted ball position drifts
further than a fixed threshold from the real one. Reported as a distribution over many starting
states, not a single number.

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
