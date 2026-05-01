"""
Q-Learning Agent for Taxi-v3 environment.

This module defines the QLearningAgent class which maintains a Q-table and
implements epsilon-greedy action selection and the Q-learning update rule.
"""

import numpy as np


class QLearningAgent:
    """
    A Q-Learning agent that learns to navigate the Taxi-v3 environment.

    The agent uses an epsilon-greedy policy for exploration and updates its
    Q-table using the standard Q-learning (off-policy TD control) update rule:

        Q(s, a) = Q(s, a) + alpha * [r + gamma * max_a'(Q(s', a')) - Q(s, a)]

    Attributes:
        state_size  (int):   Number of discrete states in the environment.
        action_size (int):   Number of discrete actions available.
        lr          (float): Learning rate (alpha).
        gamma       (float): Discount factor for future rewards.
        epsilon     (float): Current exploration probability.
        epsilon_decay (float): Multiplicative decay applied to epsilon each step.
        epsilon_min (float): Lower bound on epsilon.
        q_table     (ndarray): Q-value table of shape (state_size, action_size).
    """

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
    ):
        """
        Initialise the Q-Learning agent.

        Args:
            state_size      (int):   Total number of states in the environment.
            action_size     (int):   Total number of actions in the environment.
            learning_rate   (float): Step-size parameter alpha (default 0.1).
            discount_factor (float): Discount factor gamma (default 0.99).
            epsilon         (float): Initial exploration rate (default 1.0).
            epsilon_decay   (float): Per-step multiplicative decay for epsilon
                                     (default 0.995).
            epsilon_min     (float): Minimum value epsilon can reach (default 0.01).
        """
        self.state_size = state_size
        self.action_size = action_size

        # Hyperparameters
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Initialise Q-table to zeros: rows = states, cols = actions
        self.q_table = np.zeros((state_size, action_size))

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def choose_action(self, state):
        """
        Select an action using an epsilon-greedy policy.

        With probability epsilon a random action is chosen (exploration);
        otherwise the action with the highest Q-value for the given state is
        chosen (exploitation).

        Args:
            state (int): The current discrete state index.

        Returns:
            int: The chosen action index.
        """
        if np.random.rand() < self.epsilon:
            # Explore: pick a random action
            return np.random.randint(self.action_size)
        else:
            # Exploit: pick the greedy action
            return int(np.argmax(self.q_table[state]))

    # ------------------------------------------------------------------
    # Learning update
    # ------------------------------------------------------------------

    def learn(self, state, action, reward, next_state, done):
        """
        Update the Q-table using the Q-learning (Bellman) update rule.

        Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a'(Q(s', a')) - Q(s, a)]

        When the episode is done, the future-reward term is zero (no next state).
        Epsilon is decayed after each non-terminal step so that exploration
        gradually gives way to exploitation over time.

        Args:
            state      (int):   Current state index.
            action     (int):   Action taken in the current state.
            reward     (float): Reward received after taking the action.
            next_state (int):   State index reached after the action.
            done       (bool):  Whether the episode has ended.
        """
        # Current Q-value estimate
        current_q = self.q_table[state, action]

        if done:
            # Terminal state: no future rewards
            td_target = reward
        else:
            # Bellman target: immediate reward + discounted future value
            td_target = reward + self.gamma * np.max(self.q_table[next_state])

        # Temporal-difference error
        td_error = td_target - current_q

        # Q-table update
        self.q_table[state, action] += self.lr * td_error

        # Decay epsilon (only when the episode is still running)
        if not done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_q_table(self):
        """
        Return a copy of the current Q-table.

        Returns:
            ndarray: A copy of the Q-table with shape (state_size, action_size).
        """
        return self.q_table.copy()
