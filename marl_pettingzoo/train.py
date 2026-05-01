import torch
import numpy as np
from pettingzoo.mpe import simple_tag_v3
from marl import IndependentDQNAgent, ReplayBuffer
import os

def train():
    env = simple_tag_v3.env(num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=25, continuous_actions=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} using Independent Q-Learning")

    env.reset()
    
    agents = {}
    buffers = {}
    
    # Initialize agents and buffers dynamically
    for agent_id in env.agents:
        obs_space = env.observation_space(agent_id).shape[0]
        act_space = env.action_space(agent_id).n
        
        agents[agent_id] = IndependentDQNAgent(obs_space, act_space, device)
        buffers[agent_id] = ReplayBuffer(capacity=50000)
        print(f"Agent {agent_id}: Obs dim {obs_space}, Act dim {act_space}")

    max_episodes = 2000
    batch_size = 64
    
    os.makedirs("models", exist_ok=True)
    
    start_episode = 1
    import glob, re
    for a_id in agents:
        checkpoints = glob.glob(f"models/{a_id}_ep_*.pth")
        if checkpoints:
            latest_ep = max([int(re.findall(r'\d+', c)[0]) for c in checkpoints])
            model_path = f"models/{a_id}_ep_{latest_ep}.pth"
            agents[a_id].policy_net.load_state_dict(torch.load(model_path, map_location=device))
            agents[a_id].target_net.load_state_dict(torch.load(model_path, map_location=device))
            start_episode = max(start_episode, latest_ep + 1)
            print(f"Loaded {model_path} for {a_id}.")
            
    if start_episode > 1:
        print(f"Resuming training from episode {start_episode - 1}...")
    
    for episode in range(start_episode, max_episodes + 1):
        env.reset()
        
        episode_rewards = {agent: 0.0 for agent in env.agents}
        last_obs = {agent: None for agent in env.agents}
        last_act = {agent: None for agent in env.agents}
        
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            
            # Record experience if this agent took an action previously
            if last_obs[agent] is not None and last_act[agent] is not None:
                done = termination or truncation
                buffers[agent].push(last_obs[agent], last_act[agent], float(reward), observation, float(done))
                episode_rewards[agent] += float(reward)
                
                # Train step
                agents[agent].update(buffers[agent], batch_size)
            
            if termination or truncation:
                action = None
            else:
                action = agents[agent].select_action(observation)
                last_obs[agent] = observation
                last_act[agent] = action
                
            env.step(action)
            
        # Decay epsilon at the end of the episode
        for a in agents.values():
            a.decay_epsilon()
            
        if episode % 100 == 0:
            print(f"Episode {episode}")
            for a_id in agents:
                print(f"  {a_id}: Reward = {episode_rewards[a_id]:.2f}, Epsilon = {agents[a_id].epsilon:.2f}")
                torch.save(agents[a_id].policy_net.state_dict(), f"models/{a_id}_ep_{episode}.pth")

    env.close()
    print("Training finished!")

if __name__ == "__main__":
    train()
