import gymnasium as gym
import torch
import numpy as np
from sac import SACAgent, ReplayBuffer
import os

def train():
    env_name = "BipedalWalker-v3"
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} for {env_name}")
    print(f"State dim: {state_dim}, Action dim: {action_dim}, Max action: {max_action}")
    
    agent = SACAgent(state_dim, action_dim, max_action, device)
    replay_buffer = ReplayBuffer()
    
    max_episodes = 2000
    max_timesteps = 1600 # BipedalWalker v3 limit is 1600
    batch_size = 256
    start_timesteps = 10000 # Explore randomly for N timesteps before training
    
    total_timesteps = 0
    episode_rewards = []
    
    os.makedirs("models", exist_ok=True)
    
    start_episode = 1
    import glob, re
    checkpoints = glob.glob("models/actor_ep_*.pth")
    if checkpoints:
        latest_ep = max([int(re.findall(r'\d+', c)[0]) for c in checkpoints])
        model_path = f"models/actor_ep_{latest_ep}.pth"
        agent.actor.load_state_dict(torch.load(model_path, map_location=device))
        start_episode = latest_ep + 1
        print(f"Resuming from episode {latest_ep} ({model_path})...")
    
    for episode in range(start_episode, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        
        for t in range(max_timesteps):
            total_timesteps += 1
            
            # Select action
            if total_timesteps < start_timesteps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)
            
            # Step in env
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store in buffer
            # Note: For RL, we usually don't want to use done=True if the episode hits time limit (truncated)
            mask_done = 1.0 if terminated else 0.0
            replay_buffer.push(state, action, reward, next_state, mask_done)
            
            state = next_state
            episode_reward += reward
            
            # Train step
            if len(replay_buffer) > batch_size:
                agent.update(replay_buffer)
                
            if done:
                break
                
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-100:])
        
        print(f"Episode: {episode} | Reward: {episode_reward:.2f} | 100-Ep Avg: {avg_reward:.2f} | Steps: {t+1}")
        
        if episode % 100 == 0:
            torch.save(agent.actor.state_dict(), f"models/actor_ep_{episode}.pth")

    env.close()

if __name__ == "__main__":
    train()
