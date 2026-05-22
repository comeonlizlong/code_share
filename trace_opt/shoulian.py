import numpy as np
import matplotlib.pyplot as plt

# 加载两种功率的奖励数据
rewards_p20 = np.load("reward/rewards_p20_2ma_1.npy")  # 功率20
rewards_p0 = np.load("reward/rewards_p0_2ma.npy")    # 功率0
plt.rcParams['font.family'] = "Times New Roman"
# 设置平滑窗口
window_size = 50

# 对两条曲线分别进行平滑处理
def smooth_rewards(rewards, window):
    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
    return smoothed

smoothed_p20 = smooth_rewards(rewards_p20, window_size)
smoothed_p0 = smooth_rewards(rewards_p0, window_size)

# 创建纯白色背景的图表
plt.figure(figsize=(14, 8), dpi=600, facecolor='white')
plt.rcParams.update({'font.size': 22})

# 原始数据对比（半透明）
plt.plot(rewards_p20, alpha=0.5, color='#3E4F94')
plt.plot(rewards_p0, alpha=0.5, color='#F09BA0')

# 平滑曲线对比（突出趋势）
plt.plot(range(window_size-1, len(rewards_p20)), smoothed_p20,
         linewidth=3, color='#3E4F94', label='20dB')
plt.plot(range(window_size-1, len(rewards_p0)), smoothed_p0,
         linewidth=3, color='#A51C36', label='0dB')

# 专业图表设置
plt.xlabel('Episode', fontsize=22, labelpad=10)
plt.ylabel('Accumulative reward per epospde', fontsize=22, labelpad=10)
plt.grid(True, alpha=0.2, linestyle='--')

# 添加图例（仅保留4个条目）
plt.legend(prop={'size': 22}, loc='lower right', framealpha=0.9)


props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')


# 设置白色背景并调整坐标轴范围
plt.gca().set_facecolor('white')
plt.xlim([0, max(len(rewards_p20), len(rewards_p0))])
plt.tight_layout(rect=[0, 0, 1, 0.96])

# 保存高质量对比图
plt.savefig('power_comparison_performance.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.show()