import gymnasium as gym
import torch
import time
import os
import argparse
from train import make_env, TransposeObservation
from dqn_cnn import CNNAgent

def evaluate(model_path):
    # render_mode="human" pops up the Atari display window!
    env = make_env("PongNoFrameskip-v4", render_mode="human")
    env = TransposeObservation(env)
    
    channels = 4
    action_dim = env.action_space.n
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    agent = CNNAgent(channels, action_dim, device)
    
    if os.path.exists(model_path):
        agent.policy_net.load_state_dict(torch.load(model_path, map_location=device))
        agent.epsilon = 0.05  # A little randomness to avoid infinite repeating loops
        print(f"Loaded model from {model_path}")
    else:
        print("Model file not found. Running with untrained agent.")
        
    episodes = 3
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
            
            time.sleep(0.01) # Slow down rendering if needed
            
        print(f"Demo Episode {ep+1} | Reward: {episode_reward}")

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/cnn_ep_2000.pth", help="Path to cnn model")
    args = parser.parse_args()
    evaluate(args.model)
