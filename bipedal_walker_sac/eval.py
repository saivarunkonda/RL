import gymnasium as gym
import torch
from sac import SACAgent
import time
import argparse
import os

def evaluate(model_path):
    env = gym.make("BipedalWalker-v3", render_mode="human")
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    agent = SACAgent(state_dim, action_dim, max_action, device)
    
    if os.path.exists(model_path):
        agent.actor.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print("Model file not found. Running with untrained actor.")
        
    episodes = 5
    for ep in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
            
            time.sleep(0.01) # Control rendering speed
            
        print(f"Evaluation Episode {ep+1} | Reward: {episode_reward:.2f}")

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/actor_ep_100.pth", help="Path to actor model")
    args = parser.parse_args()
    evaluate(args.model)
