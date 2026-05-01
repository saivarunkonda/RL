import torch
from pettingzoo.mpe import simple_tag_v3
from marl import IndependentDQNAgent
import time
import os

def evaluate():
    # Pass render_mode="human" to see the agents moving in a window!
    env = simple_tag_v3.env(num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=100, continuous_actions=False, render_mode="human")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    env.reset()
    agents = {}
    
    for agent_id in env.agents:
        obs_space = env.observation_space(agent_id).shape[0]
        act_space = env.action_space(agent_id).n
        agents[agent_id] = IndependentDQNAgent(obs_space, act_space, device)
        
        # Load pre-trained models if they exist
        model_path = f"models/{agent_id}_ep_2000.pth"
        if os.path.exists(model_path):
            agents[agent_id].policy_net.load_state_dict(torch.load(model_path, map_location=device))
            agents[agent_id].epsilon = 0.05 # Tiny random exploration
            print(f"Loaded {model_path} for {agent_id}")
        else:
            print(f"Model {model_path} not found. Running {agent_id} randomly.")
            
    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        
        if termination or truncation:
            action = None
        else:
            action = agents[agent].select_action(observation)
            
        env.step(action)
        
        # Adding a tiny sleep so the demo isn't too fast to see
        time.sleep(0.03)

    env.close()

if __name__ == "__main__":
    evaluate()
