import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from collections import deque

from trace_opt.Env_2MA import Env_MA


# Define the Actor and Critic networks for PPO
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.layer1 = nn.Linear(state_dim, 400)
        self.layer2 = nn.Linear(400, 300)
        self.mu_head = nn.Linear(300, action_dim)
        self.sigma_head = nn.Linear(300, action_dim)

        # Action range
        self.action_scale = 1.0
        self.action_bias = 0.0

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        mu = self.mu_head(x)
        sigma = F.softplus(self.sigma_head(x)) + 0.001  # Ensure positive variance
        return mu, sigma

    def act(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        mu, sigma = self.forward(state)
        dist = Normal(mu, sigma)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.detach().numpy().flatten(), log_prob.detach().numpy().flatten()


class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.layer1 = nn.Linear(state_dim, 400)
        self.layer2 = nn.Linear(400, 300)
        self.value_head = nn.Linear(300, 1)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        state_value = self.value_head(x)
        return state_value


# PPO Agent
class PPO:
    def __init__(self, state_dim, action_dim):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Hyperparameters
        self.clip_epsilon = 0.2
        self.update_epochs = 10
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.batch_size = 64

        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        # Memory buffers
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

        # Reward normalization
        self.reward_mean = 0
        self.reward_std = 1

    def select_action(self, state):
        state = torch.FloatTensor(state).to(self.device)
        mu, sigma = self.actor(state)
        dist = Normal(mu, sigma)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        # Detach for numpy conversion
        return action.detach().cpu().numpy().flatten(), log_prob.detach().cpu().numpy().flatten()

    def store(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear_memory(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def normalize_reward(self):
        if len(self.rewards) > 1:
            self.reward_mean = np.mean(self.rewards)
            self.reward_std = np.std(self.rewards)
            if self.reward_std > 0:
                self.rewards = (self.rewards - self.reward_mean) / self.reward_std

    def compute_returns(self):
        returns = np.zeros_like(self.rewards)
        advantages = np.zeros_like(self.rewards)

        # Calculate discounted returns
        running_return = 0
        for t in reversed(range(len(self.rewards))):
            running_return = self.rewards[t] + self.gamma * (1 - self.dones[t]) * running_return
            returns[t] = running_return

        # Calculate advantages with GAE (Generalized Advantage Estimation)
        running_advantage = 0
        next_value = 0
        for t in reversed(range(len(self.rewards))):
            # TD residual
            td_error = self.rewards[t] + self.gamma * next_value * (1 - self.dones[t]) - self.values[t]
            running_advantage = td_error + self.gamma * self.gae_lambda * running_advantage * (1 - self.dones[t])
            advantages[t] = running_advantage
            next_value = self.values[t]

        return returns, advantages

    def update(self):
        # Normalize rewards
        self.normalize_reward()

        # Compute returns and advantages
        returns, advantages = self.compute_returns()

        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        log_probs_old = torch.FloatTensor(np.array(self.log_probs)).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Optimize policy for K epochs
        for _ in range(self.update_epochs):
            # Randomly sample mini-batches
            indices = BatchSampler(SubsetRandomSampler(range(len(self.states))), self.batch_size, False)

            for indices_batch in indices:
                states_batch = states[indices_batch]
                actions_batch = actions[indices_batch]
                log_probs_old_batch = log_probs_old[indices_batch]
                returns_batch = returns[indices_batch]
                advantages_batch = advantages[indices_batch]

                # Critic loss
                values = self.critic(states_batch).squeeze()
                critic_loss = F.mse_loss(returns_batch, values)

                # Critic optimization
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

                # Actor loss
                mu, sigma = self.actor(states_batch)
                dist = Normal(mu, sigma)
                log_probs_new = dist.log_prob(actions_batch)
                log_probs_new = log_probs_new.sum(-1, keepdim=True) if log_probs_new.dim() > 1 else log_probs_new

                ratio = torch.exp(log_probs_new - log_probs_old_batch)
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages_batch
                actor_loss = -torch.min(surr1, surr2).mean()

                # Actor optimization
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

        # Clear memory for next episode
        self.clear_memory()


# Training loop for PPO
def train_ppo(env, agent, episodes, max_timesteps):
    rewards = []
    state_dim = env.state_dim
    action_dim = env.action_dim

    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        step_count = 0

        while not done and step_count < max_timesteps:
            # Select action
            action, log_prob = agent.actor.act(state)
            value = agent.critic(torch.FloatTensor(state).to(agent.device)).detach().cpu().numpy().flatten()[0]

            # Perform action
            next_state, reward, done, _ = env.step(action)

            # Store experience
            agent.store(state, action, reward, done, log_prob, value)

            state = next_state
            episode_reward += reward
            step_count += 1

        # Update policy
        if len(agent.rewards) > 0:
            agent.update()

        rewards.append(episode_reward)
        print(f"Episode: {episode + 1}, Reward: {episode_reward:.2f}")

    np.save("ppo_rewards", rewards)
    # Save the trained policy
    torch.save(agent.actor.state_dict(), 'ppo_actor.pth')
    torch.save(agent.critic.state_dict(), 'ppo_critic.pth')
    return rewards


# Initialize environment and agent
env = Env_MA(num_MA=2, num_user=2, transmit_path=4, transmit_power=20)
state_dim = env.state_dim
action_dim = env.action_dim

agent = PPO(state_dim, action_dim)

# Train the agent
episodes = 500  # PPO often requires fewer episodes than DDPG
max_timesteps = env.T  # Environment has fixed T=10 time steps
rewards = train_ppo(env, agent, episodes, max_timesteps)


# Test the trained policy
def test_policy(env, agent):
    state = env.reset()
    done = False
    positions = []

    while not done:
        action, _ = agent.actor.act(state)
        state, _, done, _ = env.step(action)
        positions.append(env.coordinate_MA.copy())  # Store antenna positions

    return np.array(positions)


# Test and visualize
antenna_positions = test_policy(env, agent)
print("Final antenna positions:\n", antenna_positions[-1])


# Plotting function (matplotlib required)
def plot_antenna_movement(positions):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))

    # Plot each antenna's path
    for ant_idx in range(positions.shape[1]):
        x = positions[:, 0, ant_idx]
        y = positions[:, 1, ant_idx]
        plt.plot(x, y, 'o-', label=f'Antenna {ant_idx + 1}')

    plt.title('Antenna Movement Path (PPO)')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.grid(True)
    plt.legend()
    plt.axis('equal')
    plt.savefig('ppo_antenna_movement.png')
    plt.show()


# Visualize the movement paths
plot_antenna_movement(antenna_positions)