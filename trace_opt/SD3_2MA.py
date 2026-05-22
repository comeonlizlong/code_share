import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque

from trace_opt.Env_2MA import Env_MA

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

# SD3算法实现 (基于Smoothie论文)
class SD3(object):
    def __init__(self, state_dim, action_dim, max_action):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Actor网络 (与DDPG相同)
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        # 双重Critic网络 (SD3关键特性)
        self.critic1 = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=1e-3)

        self.critic2 = Critic(state_dim, action_dim).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim).to(self.device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=1e-3)

        # 参数设置
        self.max_action = max_action
        self.replay_buffer = deque(maxlen=1000000)
        self.batch_size = 64
        self.discount = 0.99
        self.tau = 0.005
        self.policy_freq = 2  # 策略延迟更新频率

        # SD3特有参数
        self.smooth_reg = 0.1  # 平滑正则化系数
        self.update_counter = 0
        self.target_noise = 0.2  # 目标动作噪声
        self.noise_clip = 0.5  # 噪声裁剪范围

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

        # 从回放缓冲区采样
        batch = random.sample(self.replay_buffer, self.batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))

        # 转换为张量
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)

        # SD3关键改进1：目标噪声平滑
        noise = (torch.randn_like(action) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
        next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

        # SD3关键改进2：双重Critic最小化目标Q
        target_Q1 = self.critic1_target(next_state, next_action)
        target_Q2 = self.critic2_target(next_state, next_action)
        target_Q = torch.min(target_Q1, target_Q2)
        target_Q = reward + (1 - done) * self.discount * target_Q.detach()

        # 计算当前Q值
        current_Q1 = self.critic1(state, action)
        current_Q2 = self.critic2(state, action)

        # Critic损失函数 (加入平滑正则化项)
        critic1_loss = F.mse_loss(current_Q1, target_Q) + self.smooth_reg * (current_Q1 - target_Q).pow(4).mean()
        critic2_loss = F.mse_loss(current_Q2, target_Q) + self.smooth_reg * (current_Q2 - target_Q).pow(4).mean()

        # 优化Critic
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        # SD3关键改进3：延迟策略更新
        self.update_counter += 1
        if self.update_counter % self.policy_freq == 0:
            # 最大化Q函数更新Actor (使用第一个Critic)
            actor_loss = -self.critic1(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Polyak平均更新目标网络
            for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


# 训练循环 (与DDPG相同，只需更换为SD3 Agent)
def train_sd3(env, agent, episodes, max_timesteps):
    rewards = []
    max_action = []

    for episode in range(episodes):
        action_new = []
        state = env.reset()
        episode_reward = 0
        best_reward = 0

        # 随时间递减的探索噪声
        noise_std = 0.1 * (1 - episode / episodes)

        for t in range(max_timesteps):
            action = agent.select_action(state, np.random.normal(0, noise_std, size=env.action_dim))
            action_new.append(action)
            next_state, reward, done, _ = env.step(action)

            agent.store(state, action, reward, next_state, done)
            agent.train()

            state = next_state
            episode_reward += reward

            if done:
                break


        rewards.append(episode_reward)
        print(f"SD3 Episode: {episode + 1}, Reward: {episode_reward:.2f}, Noise STD: {noise_std:.4f}")
    np.save("reward/SD3rewards_p-20_2ma", rewards)
    torch.save(agent.actor.state_dict(), "model_SD3/actor.pth")
    return rewards


# 使用SD3替代DDPG进行训练
env = Env_MA(num_MA=2, num_user=2, transmit_path=4, transmit_power=20)
max_action = 1.0
sd3_agent = SD3(env.state_dim, env.action_dim, max_action)

episodes = 1000
max_timesteps = env.T
rewards = train_sd3(env, sd3_agent, episodes, max_timesteps)

# 其余测试和可视化代码保持不变...

# Test the trained policy
def test_policy(env, sd3_agent):
    state = env.reset()
    done = False
    positions = []

    while not done:
        action = sd3_agent.select_action(state)
        state, _, done, _ = env.step(action)
        positions.append(env.coordinate_MA.copy())  # Store antenna positions

    return np.array(positions)


# Test and visualize
antenna_positions = test_policy(env, sd3_agent)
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