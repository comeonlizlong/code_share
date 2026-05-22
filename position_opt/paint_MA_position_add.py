
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# —— 全局设置字体为 Times New Roman ——
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.size']= 12

# —— 数据处理部分 ——
v = np.load(r"D:\code\trajectory_energy_efficient\demo1\position_opt\v_sum_single_100_power_30.npy")
t = v.reshape(100, 100)


# t_db = 20 * np.log10(np.abs(t) + 1e-12)
x = np.linspace(-1, 1, t.shape[1])
y = np.linspace(-1, 1, t.shape[0])
X, Y = np.meshgrid(x, y)
levels = np.linspace(10, 15, 17)

plt.figure(figsize=(10,6))
cf = plt.contourf(X, Y, t, levels=levels, cmap='Spectral_r', extend='both')
cs = plt.contour(X, Y, t, levels=levels, colors='k', linewidths=0.6)

# 坐标位置（根据你的实际情况调整）
initial_pos = (0, 0)     # 初始位置示例坐标
opt_pos = (-0.45,0.36)   # 优化位置示例坐标


# 绘制初始点（黑色实心）
initial_point = plt.scatter(*initial_pos, c='k', s=50, zorder=5,
                           label=f'Initial')
plt.annotate(f'Initial position\n',
             xy=initial_pos,
             xytext=(initial_pos[0]+0.15, initial_pos[1]+0.25),
             arrowprops=dict(arrowstyle="->", color='k', lw=1),
             fontsize=15,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
#
# 绘制优化点（红色空心）
optimized_point = plt.scatter(*opt_pos, facecolors='none',
                             edgecolors='blue', s=100, linewidths=2,
                             zorder=5, label=f'Optimized')
plt.annotate(f'Optimized position\n',
             xy=opt_pos,
             xytext=(opt_pos[0]+0.1, opt_pos[1]+0.1),
             arrowprops=dict(arrowstyle="->", color='blue', lw=1),
             fontsize=15,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

# —— 图例和美化 ——
plt.legend(loc='upper right', handletextpad=0.5, borderpad=1)
cbar = plt.colorbar(cf, shrink=0.8, pad=0.02)
cbar.set_label('Achievable Rate (Bits/s/Hz)', rotation=270, labelpad=15)

plt.xlabel('Normalized coordinate x/2λ')
plt.ylabel('Normalized coordinate y/2λ')
plt.xticks(np.arange(-1, 1.1, 0.5))
plt.yticks(np.arange(-1, 1.1, 0.5))
plt.grid(linestyle=':', alpha=0.5)
plt.tight_layout()
# 保存为高分辨率图片（600 dpi）
# plt.savefig('contour_plot.png', dpi=600, bbox_inches='tight')  # 文件名可自行修改
plt.show()

