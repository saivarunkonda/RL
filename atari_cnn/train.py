import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStack
import torch
import numpy as np
import os
from dqn_cnn import CNNAgent, ReplayBuffer

def make_env(env_id="PongNoFrameskip-v4", **kwargs):
    # Create the environment. Ensure to install ale-py and autorom for standard Gym Atari
    env = gym.make(env_id, **kwargs)
    
    # 1. AtariPreprocessing: Grayscale, resize to 84x84, max pooling, no-op resets, frame skipping (default skipped is 4)
    env = AtariPreprocessing(env, frame_skip=4, grayscale_obs=True, scale_obs=False, terminal_on_life_loss=True)
    
    # 2. FrameStack: Stack 4 latest frames together to give the agent a sense of motion
    env = FrameStack(env, num_stack=4)
    
    return env

class TransposeObservation(gym.ObservationWrapper):
    """PyTorch expects images in format (Channels, Height, Width).
    Gymnasium's FrameStack outputs (Height, Width, Channels) implicitly because of np stacking.
    We lazily enforce CHW shape."""
    def __init__(self, env):
        super().__init__(env)
        shape = self.observation_space.shape
        # Ensure we're taking the stacked frames to (Channels, H, W)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(shape[2] if len(shape) > 2 else shape[0], 84, 84), dtype=np.uint8
        )
        
    def observation(self, observation):
        obs = np.array(observation)
        if len(obs.shape) == 3:
            return np.transpose(obs, (2, 0, 1))
        return obs

def train():
    env = make_env("PongNoFrameskip-v4")
    env = TransposeObservation(env)
    
    channels = 4  # Since we are stacking 4 frames
    action_dim = env.action_space.n
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} with CNN. Action space: {action_dim}")

    agent = CNNAgent(channels, action_dim, device)
    buffer = ReplayBuffer(capacity=50000)
    
    max_episodes = 2000
    batch_size = 32
    update_every_steps = 4 # Training frequency
    
    os.makedirs("models", exist_ok=True)
    
    start_episode = 1
    import glob, re
    checkpoints = glob.glob("models/cnn_ep_*.pth")
    if checkpoints:
        latest_ep = max([int(re.findall(r'\d+', c)[0]) for c in checkpoints])
        model_path = f"models/cnn_ep_{latest_ep}.pth"
        agent.policy_net.load_state_dict(torch.load(model_path, map_location=device))
        agent.target_net.load_state_dict(torch.load(model_path, map_location=device))
        start_episode = latest_ep + 1
        print(f"Resuming from episode {latest_ep} ({model_path})...")
        
    total_steps = 0
    
    for episode in range(start_episode, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            total_steps += 1
            action = agent.select_action(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            
            if len(buffer) > batch_size and total_steps % update_every_steps == 0:
                agent.update(buffer, batch_size)
            
            agent.decay_epsilon()
            
        print(f"Episode {episode} | Reward {episode_reward} | Epsilon {agent.epsilon:.3f} | Total Steps {total_steps}")
        
        if episode % 50 == 0:
            torch.save(agent.policy_net.state_dict(), f"models/cnn_ep_{episode}.pth")

    env.close()

if __name__ == "__main__":
    train()
