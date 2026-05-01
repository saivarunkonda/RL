# Project 2: Lunar Lander with Deep Q-Network (DQN)

A PyTorch implementation of Deep Q-Network (DQN) applied to the Gymnasium `LunarLander-v3` environment. The agent learns to safely land a spacecraft on a landing pad using only raw state observations and discrete thrust actions.

---

## Problem Statement

The Lunar Lander environment presents the agent with an 8-dimensional continuous state vector describing the lander's position, velocity, angle, angular velocity, and leg contact sensors. The agent must choose from 4 discrete actions (do nothing, fire left engine, fire main engine, fire right engine) to guide the lander to a safe touchdown between the flag markers.

- **Reward:** +100–140 for landing, −100 for crashing, −0.3 per frame for main engine, +10 per leg contact
- **Solved Condition:** Average reward ≥ 200 over the last 100 consecutive episodes

---

## Techniques Used

| Technique | Description |
|---|---|
| **Deep Q-Network (DQN)** | Uses a neural network to approximate Q(s, a) — the expected future reward for taking action `a` in state `s` |
| **Experience Replay** | Stores past transitions in a replay buffer and samples random mini-batches to break temporal correlations in training data |
| **Target Network** | A periodically-updated copy of the online network used to generate stable TD targets, reducing oscillations during training |
| **Epsilon-Greedy Exploration** | Balances exploration and exploitation by taking random actions with probability ε (decayed over time) |

---

## Network Architecture

The Q-Network is a fully connected multi-layer perceptron (MLP):

| Layer | Input Size | Output Size | Activation |
|---|---|---|---|
| **Input → Hidden 1** | 8 (state size) | 128 | ReLU |
| **Hidden 1 → Hidden 2** | 128 | 128 | ReLU |
| **Hidden 2 → Output** | 128 | 4 (action size) | None (linear) |

- **Input:** 8 continuous state features from the environment
- **Output:** 4 Q-values, one per discrete action

---

## Project Structure

```
project2_lunar_lander_dqn/
│
├── model.py            # DQNetwork — PyTorch neural network definition
├── replay_buffer.py    # ReplayBuffer — experience replay with deque
├── agent.py            # DQNAgent — epsilon-greedy, learning, target updates
├── train.py            # Training loop — 1000 episodes, tracks rewards/losses
├── evaluate.py         # Evaluation script — loads model, runs 5 test episodes
├── visualize.py        # Plots training rewards and losses, saves PNG
├── main.py             # Entry point — runs training, visualization, summary
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation (this file)
```

---

## How to Run

### 1. Install Dependencies

```
pip install -r requirements.txt
```

> **Note:** `box2d-py` requires a C++ compiler. On Windows, install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/). On Linux/macOS, `gcc` is usually pre-installed.

### 2. Train the Agent

```
python main.py
```

This will:
- Train the DQN agent for up to 1000 episodes
- Print progress every 100 episodes
- Stop early if the environment is solved (avg reward ≥ 200)
- Save the trained model to `lunar_lander_dqn.pth`
- Save the training plot to `training_results.png`

### 3. Evaluate the Trained Agent

```
python evaluate.py
```

This loads the saved model and runs 5 test episodes with `epsilon = 0` (fully greedy), printing per-episode rewards and the average.

---

## Hyperparameters

| Hyperparameter | Value | Description |
|---|---|---|
| `state_size` | 8 | Dimensionality of observation space |
| `action_size` | 4 | Number of discrete actions |
| `hidden_size` | 128 | Neurons in each hidden layer |
| `learning_rate` | 0.001 | Adam optimizer learning rate |
| `gamma` | 0.99 | Discount factor for future rewards |
| `epsilon_start` | 1.0 | Initial exploration probability |
| `epsilon_decay` | 0.995 | Per-episode multiplicative decay |
| `epsilon_min` | 0.01 | Minimum exploration probability |
| `buffer_capacity` | 10,000 | Maximum transitions stored in replay buffer |
| `batch_size` | 64 | Number of transitions sampled per learning step |
| `target_update_freq` | 10 | Episodes between hard target network updates |
| `max_episodes` | 1,000 | Training episode budget |
| `max_steps` | 1,000 | Maximum steps per episode |

---

## Expected Results

| Milestone | Typical Episode Range |
|---|---|
| Agent begins improving | ~50–150 episodes |
| Average reward turns positive | ~150–300 episodes |
| **Environment solved (avg ≥ 200)** | **~400–600 episodes** |
| Fully stable landings | ~600–800 episodes |

Training time is approximately **5–15 minutes** on a modern CPU and **1–3 minutes** on a GPU.

The output plot (`training_results.png`) will show:
- **Top panel:** Per-episode rewards with a 50-episode rolling average overlay
- **Bottom panel:** Mean training loss per episode

---

## References

- Mnih et al. (2015) — [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) — original DQN paper
- Gymnasium — [LunarLander-v3 documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- PyTorch — [torch.nn documentation](https://pytorch.org/docs/stable/nn.html)