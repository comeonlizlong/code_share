# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F  # 添加缺失的F导入
# from trace_opt.Env_2MA_test import Env_MA
#
#
# # 定义Actor网络
# class Actor(nn.Module):
#     def __init__(self, state_dim, action_dim, max_action):
#         super(Actor, self).__init__()
#         self.layer1 = nn.Linear(state_dim, 400)
#         self.layer2 = nn.Linear(400, 300)
#         self.layer3 = nn.Linear(300, action_dim)
#         self.max_action = max_action
#
#     def forward(self, x):
#         x = F.relu(self.layer1(x))  # 使用F.relu
#         x = F.relu(self.layer2(x))  # 使用F.relu
#         x = torch.tanh(self.layer3(x))
#         return self.max_action * x
#
#
# # 初始化环境（与训练时相同的参数）
# env = Env_MA(num_MA=2, num_user=2, transmit_path=4, transmit_power=20)
#
# # 创建Actor实例并加载预训练权重
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# actor = Actor(env.state_dim, env.action_dim, max_action=1.0).to(device)
# actor.load_state_dict(torch.load('model/p20_2m_loss.pth', map_location=device))
# actor.eval()  # 设置为评估模式
#
#
# # 使用加载的模型在环境中执行
# def run_policy(env, policy):
#     state = env.reset()
#     done = False
#     episode_reward = 0
#     positions = []
#     actions = []
#
#     # 打印初始状态
#     print("初始状态:", state)
#
#     while not done:
#         # 将状态转换为张量
#         state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
#
#         # 使用策略网络选择动作
#         with torch.no_grad():
#             action = policy(state_tensor).cpu().numpy().flatten()
#
#         # 执行动作
#         next_state, reward, done, _ = env.step(action)
#
#         # 记录数据
#         actions.append(action)
#         positions.append(env.coordinate_MA.copy())
#         episode_reward += reward
#         state = next_state
#
#         # 打印每次迭代信息
#         print(f"状态: {state}, 动作: {action}, 奖励: {reward}")
#
#     return np.array(positions), np.array(actions), episode_reward
#
#
# # 执行策略并获取结果
# antenna_positions, actions, total_reward = run_policy(env, actor)
#
# print(f"总奖励: {total_reward:.2f}")
# print("最终天线位置:\n", antenna_positions[-1])
# print(f"执行了 {len(actions)} 个动作序列")
#
#
# # 可视化天线的移动轨迹
# def plot_antenna_movement(positions):
#     import matplotlib.pyplot as plt
#     plt.figure(figsize=(10, 6))
#
#     # 注意索引顺序调整: positions = [timestep, antenna, coordinate]
#     for ant_idx in range(positions.shape[1]):
#         x = positions[:, ant_idx, 0]
#         y = positions[:, ant_idx, 1]
#         plt.plot(x, y, 'o-', label=f'Antenna {ant_idx + 1}')
#
#     # 标记起点和终点
#     for ant_idx in range(positions.shape[1]):
#         start_x, start_y = positions[0, ant_idx, 0], positions[0, ant_idx, 1]
#         end_x, end_y = positions[-1, ant_idx, 0], positions[-1, ant_idx, 1]
#         plt.plot(start_x, start_y, 'g^', markersize=10, label=f'Start {ant_idx + 1}' if ant_idx == 0 else "")
#         plt.plot(end_x, end_y, 'rs', markersize=10, label=f'End {ant_idx + 1}' if ant_idx == 0 else "")
#
#     # 添加用户位置（根据你的环境实现）
#     if hasattr(env, 'user_coord'):
#         for user_idx in range(len(env.user_coord)):
#             x, y = env.user_coord[user_idx, :2]
#             plt.plot(x, y, 'kx', markersize=10, label=f'User {user_idx + 1}' if user_idx == 0 else "")
#
#     plt.title('Antenna Movement Path')
#     plt.xlabel('X Coordinate')
#     plt.ylabel('Y Coordinate')
#     plt.grid(True)
#     plt.legend()
#     plt.axis('equal')
#     plt.savefig('antenna_movement.png')
#     plt.show()
#
#
# # 可视化结果
# plot_antenna_movement(antenna_positions)
#
# # 如果需要保存动作序列
# np.save('loaded_actions.npy', actions)
#
#
