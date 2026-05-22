import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque

from trace_opt.Env_2MA_loss import Env_MA


# Define the Actor and Critic networks
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer1 = nn.Linear(state_dim, 400)
        self.layer2 = nn.Linear(400, 300)
        self.layer3 = nn.Linear(300, action_dim)
        self.max_action = max_action

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = torch.tanh(self.layer3(x))
        return self.max_action * x


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, 1)

    def forward(self, x, u):
        x = F.relu(self.l1(torch.cat([x, u], 1)))
        x = F.relu(self.l2(x))
        x = self.l3(x)
        return x


# Define the DDPG agent
class DDPG(object):
    def __init__(self, state_dim, action_dim, max_action):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.max_action = max_action
        self.replay_buffer = deque(maxlen=1000000)
        self.batch_size = 64
        self.discount = 0.99
        self.tau = 0.005

    def select_action(self, state, noise=None):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state).cpu().data.numpy().flatten()
        if noise is not None:
            action = (action + noise).clip(-self.max_action, self.max_action)
        return action

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        # Sample batch from replay buffer
        batch = random.sample(self.replay_buffer, self.batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))

        # Convert to tensors
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)

        # Compute the target Q value
        next_action = self.actor_target(next_state)
        target_Q = self.critic_target(next_state, next_action)
        target_Q = reward + (1 - done) * self.discount * target_Q.detach()

        # Get current Q estimate
        current_Q = self.critic(state, action)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q, target_Q)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Compute actor loss
        actor_loss = -self.critic(state, self.actor(state)).mean()

        # Optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update target networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


# Training loop
def train_ddpg(env, agent, episodes, max_timesteps):
    rewards = []
    max_action = []

    state_dim = env.state_dim
    action_dim = env.action_dim

    for episode in range(episodes):
        action_new = []
        state = env.reset()
        episode_reward = 0
        best_reward = 0

        # Initialize OU noise for exploration
        noise_std = 0.1 * (1 - episode / episodes)  # Decrease noise over time

        for t in range(max_timesteps):
            # Select action with exploration noise
            action = agent.select_action(state, np.random.normal(0, noise_std, size=action_dim))
            action_new.append(action)
            # Perform action
            next_state, reward, done, _ = env.step(action)

            # Store experience
            agent.store(state, action, reward, next_state, done)

            # Train agent
            agent.train()

            state = next_state
            episode_reward += reward


            if done:
                break
        if best_reward<episode_reward:
            max_reward = episode_reward
            max_action=action_new
            np.save("action/p15_2m_loss",max_action)
        rewards.append(episode_reward)
        print(f"Episode: {episode + 1}, Reward: {episode_reward:.2f}, Noise STD: {noise_std:.4f}")
    np.save("reward/rewards_p15_2ma_loss",rewards)
    # Save the trained policy+
    torch.save(agent.actor.state_dict(), 'model/p15_2m_loss.pth')
    return rewards


# Initialize environment and agent
env = Env_MA(num_MA=2, num_user=2, transmit_path=4, transmit_power=15)
max_action = 1.0  # Action range [-1, 1].
agent = DDPG(env.state_dim, env.action_dim, max_action)

# Train the agent
episodes = 10000
max_timesteps = env.T  # Environment has fixed T=10 time steps
rewards = train_ddpg(env, agent, episodes, max_timesteps)


# Test the trained policy
def test_policy(env, agent):
    state = env.reset()
    done = False
    positions = []

    while not done:
        action = agent.select_action(state)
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

    plt.title('Antenna Movement Path')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.grid(True)
    plt.legend()
    plt.axis('equal')
    plt.show()


# Visualize the movement paths
plot_antenna_movement(antenna_positions)