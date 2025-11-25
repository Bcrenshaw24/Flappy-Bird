import argparse
from datetime import datetime, timedelta
import flappy_bird_gymnasium
import gymnasium
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import random

import torch
from torch import nn

import os

import matplotlib.pyplot as plt
import matplotlib

import numpy as np

DATE_FORMAT = "%m-%d %H:%M:%S"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

matplotlib.use('Agg')

class Agent:

    def __init__(self, hyperparameter_set): 
        with open("hyperparameters.yaml", 'r') as file:
            all_hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = all_hyperparameter_sets[hyperparameter_set]

            self.env_id = hyperparameters["env_id"]
            self.replay_memory_size = hyperparameters["replay_memory_size"]
            self.mini_batch_size = hyperparameters["mini_batch_size"]
            self.epsilon_init = hyperparameters["epsilon_init"]
            self.epsilon_decay = hyperparameters["epsilon_decay"]
            self.epsilon_min = hyperparameters["epsilon_min"]
            self.network_sync_rates = hyperparameters["network_sync_rates"]
            self.learning_rate_a = hyperparameters["learning_rate_a"]
            self.discount_factor_g = hyperparameters["discount_factor_g"]
            self.fc1_nodes = hyperparameters["fc1_nodes"]
            self.stop_on_reward = hyperparameters["stop_on_reward"]
            self.env_make_params = hyperparameters.get("env_make_params", {})
            self.enable_double_dqn = hyperparameters.get("enable_double_dqn", False)
            self.loss_fn = torch.nn.MSELoss()
            self.optimizer = None 

            self.LOG_FILE = os.path.join(RUNS_DIR, f"{hyperparameter_set}_log.txt")
            self.MODEL_FILE = os.path.join(RUNS_DIR, f"{hyperparameter_set}_model.pth")
            self.GRAPH_FILE = os.path.join(RUNS_DIR, f"{hyperparameter_set}_graph.png")

    def run(self, is_training=True, is_rendering=True):
        if is_training:
            start_time = datetime.now()
            last_graph_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training Starting..."
            print(log_message)
            with open(self.LOG_FILE, 'a') as log_file:
                log_file.write(log_message + "\n")
            

        env = gymnasium.make(self.env_id, render_mode="human" if is_rendering else None, **self.env_make_params)

        num_actions = env.action_space.n
        num_states = env.observation_space.shape[0]

        policy_net = DQN(num_states, num_actions, hidden_dim=self.fc1_nodes, enable_dueling=True)

        rewards_per_episode = []
   

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            
            target_net = DQN(num_states, num_actions, hidden_dim=self.fc1_nodes, enable_dueling=True)
            target_net.load_state_dict(policy_net.state_dict())

            self.optimizer = torch.optim.Adam(policy_net.parameters(), lr=self.learning_rate_a)
            epsilon_history = []

            steps = 0

            best_reward = float('-inf')
        else: 
            policy_net.load_state_dict(torch.load(self.MODEL_FILE))

            policy_net.eval()

        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float)
            terminated = False
            episode_reward = 0

            while not terminated and episode_reward < self.stop_on_reward:
                
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64)
                else:
                    with torch.no_grad():
                        action = policy_net(state.unsqueeze(0)).squeeze().argmax()

                # Processing:
                new_state, reward, terminated, _, info = env.step(action.item())
                new_state = torch.tensor(new_state, dtype=torch.float)
                episode_reward += reward
                reward = torch.tensor(reward, dtype=torch.float)
                
                
                if is_training: 
                    memory.append((state, action, new_state, reward, terminated))
                    steps += 1
                state = new_state
            
            
            rewards_per_episode.append(episode_reward)
            if is_training:
                if episode_reward > best_reward:
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {episode_reward:0.1f} ({(episode_reward-best_reward)/best_reward*100:+.1f}%) at episode {episode}, saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as log_file:
                        log_file.write(log_message + "\n")
                    torch.save(policy_net.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward
            
                current_time = datetime.now()
                if current_time - last_graph_time > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, epsilon_history)
                    last_graph_time = current_time


                if len(memory) > self.mini_batch_size:
                    mini_batch = memory.sample(self.mini_batch_size)

                    self.optimize(mini_batch, policy_net, target_net)

                    epsilon = max(epsilon  * self.epsilon_decay, self.epsilon_min)
                    epsilon_history.append(epsilon)
                

                    if steps > self.network_sync_rates:
                        target_net.load_state_dict(policy_net.state_dict())
                        steps = 0

    def optimize(self, mini_batch, policy_net, target_net):

        states, actions, new_states, rewards, terminations = zip(*mini_batch) 

        states = torch.stack(states)

        actions = torch.stack(actions)

        new_states = torch.stack(new_states)

        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float()

        with torch.no_grad():
            if self.enable_double_dqn:
                best_actions = policy_net(new_states).argmax(1)
                target_q = rewards + (1 - terminations) * self.discount_factor_g * target_net(new_states).gather(1, best_actions.unsqueeze(1)).squeeze()
            else:
                target_q = rewards + (1 - terminations) * self.discount_factor_g * target_net(new_states).max(1)[0]
        
        current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
    def save_graph(self, rewards_per_episode, epsilon_history): 
        fig = plt.figure(1)

        mean_rewards = np.zeros(len(rewards_per_episode))

        for x in range(len(mean_rewards)): 
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x-99):x+1])
        plt.subplot(121)
        plt.ylabel("Average Reward (100 eps)")
        plt.plot(mean_rewards)
        
        plt.subplot(122)

        plt.ylabel("Epsilon Decay")
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace=1.0, hspace=1.0)

        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or test model")
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', action='store_true', help='Training mode')
    parser.add_argument('--render', action='store_true', help='Render the environment')
    args = parser.parse_args()

    dql = Agent(args.hyperparameters)

    if args.train and args.render:
        dql.run(is_training=True, is_rendering=True)
    elif args.train:
        dql.run(is_training=True, is_rendering=False)
    else:
        dql.run(is_training=False, is_rendering=True)
    