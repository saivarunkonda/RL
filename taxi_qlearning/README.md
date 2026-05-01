# Project 1: Taxi Navigation with Q-Learning

## Problem Statement

The **Taxi-v3** environment (from OpenAI Gym) is a classic reinforcement learning grid-world problem.
A taxi agent operates on a 5x5 grid and must:

1. Navigate to a passenger's location
2. Pick up the passenger
3. Navigate to the destination
4. Drop off the passenger

The agent receives rewards and penalties at each step, and must learn an optimal policy through
trial and error — without any prior knowledge of the environment.

**State space:** 500 discrete states (25 taxi positions × 5 passenger locations × 4 destinations)
**Action space:** 6 discrete actions (South, North, East, West, Pickup, Dropoff)

---

## Technique Used: Q-Learning

Q-Learning is a **model-free, off-policy** temporal difference (TD) reinforcement learning algorithm.
It learns an action-value function Q(s, a) that estimates the expected cumulative reward of taking
action `a` in state `s` and following the optimal policy thereafter.

### Q-Learning Update Rule

```
Q(s, a) = Q(s, a) + alpha * [r + gamma * max(Q(s', a')) - Q(s, a)]
```

Where:
- `Q(s, a)`         — Current Q-value for state s and action a
- `alpha`           — Learning rate (how fast the agent updates its knowledge)
- `r`               — Reward received after taking action a in state s
- `gamma`           — Discount factor (how much future rewards are valued)
- `max(Q(s', a'))`  — Maximum Q-value over all actions in the next state s'
- `[r + gamma * max(Q(s', a')) - Q(s, a)]` — TD error (the "surprise" signal)

The agent uses an **epsilon-greedy** strategy for exploration:
- With probability `epsilon`: choose a **random** action (explore)
- With probability `1 - epsilon`: choose the **best known** action (exploit)

Epsilon decays over time so the agent gradually shifts from exploration to exploitation.

---

## Project Structure

```
project1_taxi_qlearning/
│
├── agent.py            # Q-Learning agent (Q-table, choose_action, learn)
├── train.py            # Training loop — runs episodes and saves the Q-table
├── evaluate.py         # Evaluation script — loads Q-table and tests greedy policy
├── visualize.py        # Plots training curves and Q-table heatmap
├── main.py             # Entry point — ties training, evaluation, and visualization
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

**Generated files (after running):**
```
├── qtable.npy              # Saved Q-table (500 x 6 numpy array)
├── training_results.png    # Reward and steps curves with rolling averages
└── qtable_heatmap.png      # Heatmap of max Q-values per state
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (Train + Evaluate + Visualize)

```bash
python main.py
```

This will:
- Train the Q-Learning agent for 2000 episodes
- Save the Q-table to `qtable.npy`
- Generate and save plots (`training_results.png`, `qtable_heatmap.png`)
- Run 10 evaluation episodes with the greedy policy
- Print a summary of training results

### 3. Train Only

```bash
python train.py
```

### 4. Evaluate a Saved Q-Table

```bash
python evaluate.py
```

> **Note:** Make sure `qtable.npy` exists before running `evaluate.py`.
> Run `train.py` or `main.py` first to generate it.

### 5. Generate Visualizations Only

```bash
python visualize.py
```

> **Note:** This requires `qtable.npy` to exist.

---

## Hyperparameters

| Hyperparameter      | Value   | Description                                           |
|---------------------|---------|-------------------------------------------------------|
| `learning_rate`     | 0.1     | Step size for Q-value updates (alpha)                 |
| `discount_factor`   | 0.99    | Weight given to future rewards (gamma)                |
| `epsilon`           | 1.0     | Initial exploration rate (100% random at start)       |
| `epsilon_decay`     | 0.995   | Multiplicative decay applied to epsilon each step     |
| `epsilon_min`       | 0.01    | Minimum exploration rate (never fully stops exploring)|
| `episodes`          | 2000    | Total number of training episodes                     |
| `state_size`        | 500     | Number of discrete states in Taxi-v3                  |
| `action_size`       | 6       | Number of discrete actions in Taxi-v3                 |

---

## Expected Results

After 2000 training episodes, the agent should converge to a **near-optimal policy**:

| Metric                        | Expected Value      |
|-------------------------------|---------------------|
| Average reward (last 200 eps) | ~7 to ~9            |
| Average steps (last 200 eps)  | ~13 to ~17          |
| Best single episode reward    | ~15 to ~20          |
| Evaluation avg reward         | ~7 to ~9            |

### Learning Curve Behaviour

- **Episodes 1–200:** High exploration, large variance, mostly negative rewards
- **Episodes 200–800:** Rapid improvement as the agent discovers useful policies
- **Episodes 800–2000:** Convergence — rewards plateau near optimal values

The rolling average line in `training_results.png` should show a clear upward trend in rewards
and a downward trend in steps-per-episode, confirming successful learning.

---

## Environment Details

| Property          | Value                                      |
|-------------------|--------------------------------------------|
| Environment ID    | `Taxi-v3`                                  |
| Library           | OpenAI Gym (`gym==0.26.2`)                 |
| State Space       | Discrete(500)                              |
| Action Space      | Discrete(6)                                |
| Max Steps/Episode | 200 (Gym default)                          |
| Reward: step      | -1 per timestep                            |
| Reward: bad drop  | -10 for illegal pickup/dropoff             |
| Reward: success   | +20 for successful passenger delivery      |

---

## References

- Watkins, C.J.C.H. (1989). *Learning from Delayed Rewards*. PhD Thesis, Cambridge University.
- Dietterich, T. G. (2000). *Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition.*
- OpenAI Gym Documentation: https://www.gymlibrary.dev/environments/toy_text/taxi/