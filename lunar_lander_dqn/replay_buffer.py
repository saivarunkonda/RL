"""
replay_buffer.py
----------------
Experience Replay Buffer for the DQN agent.

Stores past (state, action, reward, next_state, done) transitions and
allows random mini-batch sampling to break temporal correlations during
training.
"""

import collections
import random

import numpy as np


class ReplayBuffer:
    """
    Fixed-size circular buffer that stores experience tuples.

    When the buffer is full, the oldest transition is automatically
    discarded (FIFO) thanks to collections.deque with a maxlen.
    """

    def __init__(self, capacity: int = 10000):
        """
        Initialize the replay buffer.

        Args:
            capacity (int): Maximum number of transitions to store.
                            Once full, the oldest entry is overwritten.
        """
        self.buffer = collections.deque(maxlen=capacity)
        self.capacity = capacity

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push(self, state, action, reward, next_state, done):
        """
        Store a single transition in the buffer.

        Args:
            state      : Current environment observation (array-like).
            action     : Action taken (int).
            reward     : Scalar reward received.
            next_state : Next environment observation (array-like).
            done       : Whether the episode ended (bool or 0/1 int).
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """
        Randomly sample a mini-batch of transitions.

        Args:
            batch_size (int): Number of transitions to sample.

        Returns:
            Tuple of five numpy arrays:
                states      : shape (batch_size, state_dim)
                actions     : shape (batch_size,)
                rewards     : shape (batch_size,)
                next_states : shape (batch_size, state_dim)
                dones       : shape (batch_size,)  — float32 (0.0 or 1.0)
        """
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} transitions from a buffer "
                f"that only contains {len(self.buffer)} entries."
            )

        transitions = random.sample(self.buffer, batch_size)

        # Unzip the list of tuples into separate component lists, then
        # convert each to a numpy array with the appropriate dtype.
        states, actions, rewards, next_states, dones = zip(*transitions)

        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        # Store done flags as float32 so they can multiply tensors directly
        # in the Bellman update: target = r + gamma * max_Q * (1 - done)
        dones = np.array(dones, dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return the current number of transitions stored in the buffer."""
        return len(self.buffer)
