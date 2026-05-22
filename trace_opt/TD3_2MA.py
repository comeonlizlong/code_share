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

# TD3算法实现
class TD3(object):
    def __init__(self, state_dim, action_dim, max_action):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_action = max_action

        # Actor网络
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)

        # 双Critic网络（TD3核心改进）
        self.critic1 = Critic(state_dim, action_dim).to(self.device)
        self.critic2 = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=1e-3
        )

        self.replay_buffer = deque(maxlen=1000000)
        self.batch_size = 64
        self.discount = 0.99
        self.tau = 0.005  # 目标网络软更新参数

        # TD3特有参数
        self.policy_noise = 0.2  # 目标策略的噪声标准差
        self.noise_clip = 0.5  # 噪声裁剪范围
        self.policy_freq = 2  # Actor更新频率（每2次Critic更新更新1次Actor）

        self.total_train_steps = 0  # 用于跟踪训练步数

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

        # 更新计数器
        self.total_train_steps += 1

        # 从经验回放池中采样
        batch = random.sample(self.replay_buffer, self.batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))

        # 转换为tensor
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)

        with torch.no_grad():
            # 目标策略动作添加噪声（目标策略平滑）
            noise = (
                    torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_action = (
                    self.actor_target(next_state) + noise
            ).clamp(-self.max_action, self.max_action)

            # 计算目标Q值（取双Critic的最小值）
            target_Q1 = self.critic1_target(next_state, next_action)
            target_Q2 = self.critic2_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.discount * target_Q

        # 获取当前Critic估计值
        current_Q1 = self.critic1(state, action)
        current_Q2 = self.critic2(state, action)

        # 计算Critic损失
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        # 优化Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 延迟策略更新（每policy_freq步更新一次Actor）
        if self.total_train_steps % self.policy_freq == 0:
            # 计算Actor损失（使用Critic1）
            actor_loss = -self.critic1(state, self.actor(state)).mean()

            # 优化Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # 目标网络软更新（Actor和双Critic）
            for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


# 训练循环（与DDPG基本一致，但使用TD3代理）
def train_td3(env, agent, episodes, max_timesteps):
    rewards = []
    max_action = []

    state_dim = env.state_dim
    action_dim = env.action_dim

    for episode in range(episodes):
        action_new = []
        state = env.reset()
        episode_reward = 0
        best_reward = 0

        # 初始化噪声（可以使用Ornstein-Uhlenbeck噪声）
        noise_std = 0.1 * (1 - episode / episodes)  # 随时间减少噪声

        for t in range(max_timesteps):
            # 选择带探索噪声的动作
            action = agent.select_action(state, np.random.normal(0, noise_std, size=action_dim))
            action_new.append(action)

            # 执行动作
            next_state, reward, done, _ = env.step(action)

            # 存储经验
            agent.store(state, action, reward, next_state, done)

            # 训练代理
            agent.train()

            state = next_state
            episode_reward += reward

            if done:
                break

        if best_reward < episode_reward:
            max_reward = episode_reward
            max_action = action_new

        rewards.append(episode_reward)
        print(f"Episode: {episode + 1}, Reward: {episode_reward:.2f}, Noise STD: {noise_std:.4f}")

    # 保存结果
    np.save("reward/rewards_td3_20", rewards)
    torch.save(agent.actor.state_dict(), 'model/td3_agent_20.pth')

    return rewards


# 初始化环境和代理（使用TD3）
env = Env_MA(num_MA=2, num_user=2, transmit_path=4, transmit_power=20)
max_action = 1.0
td3_agent = TD3(env.state_dim, env.action_dim, max_action)

# 训练代理
episodes = 10000
max_timesteps = env.T
rewards = train_td3(env, td3_agent, episodes, max_timesteps)


# 测试训练好的策略（与DDPG相同）
def test_policy(env, agent):
    state = env.reset()
    done = False
    positions = []

    while not done:
        action = agent.select_action(state)
        state, _, done, _ = env.step(action)
        positions.append(env.coordinate_MA.copy())  # 存储天线位置

    return np.array(positions)


# 测试并可视化
antenna_positions = test_policy(env, td3_agent)
print("Final antenna positions:\n", antenna_positions[-1])


# 可视化函数（保持不变）
def plot_antenna_movement(positions):
    # 保持与之前相同的绘图代码
    pass