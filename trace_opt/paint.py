import matplotlib.pyplot as plt

plt.rcParams['font.family'] = "Times New Roman"
import numpy as np
points_set1 = [
    (0.2, 0.2),    # 点1
    (0.248, 0.18919449),    # 点2
    (0.296, 0.17947852),   # 点3
    (3.43993706e-01, 1.88324012e-01),   # 点4
    (3.55588582e-01, 1.92140023e-01),   # 点5
    (3.55348669e-01, 1.91984716e-01),   # 点6
    (3.50122717e-01, 1.92128343e-01),    # 点7
    (3.45079556e-01, 1.93684215e-01),  # 点8
    ( 3.49963930e-01, 1.96300646e-01),  # 点9
    (3.60400755e-01, 1.94705149e-01) ,    # 点10
    (3.55121167e-01,1.93009880e-01)
]
points_set2 = [
    (0.6, 0.2),  # 点1
    (0.648, 0.24588151),  # 点2
    (0.69599978, 0.2719271),  # 点3
    (7.04918719e-01, 2.75614339e-01),  # 点4
    (7.06903122e-01, 2.74722307e-01),   # 点5
    (7.03378884e-01, 2.72407025e-01),   # 点6
    (7.03319750e-01, 2.72917353e-01),   # 点7
    (7.05872656e-01, 2.72016227e-01),   # 点8
    (7.09600052e-01, 2.70470906e-01),   # 点9
    (7.02680673e-01, 2.75019499e-01),    # 点10
    (7.02129497e-01,2.74040626e-01)
]
points_set3 = [
    (0.2, 0.2),    # 点1
    (2.48000000e-01, 2.09451379e-01),    # 点2
    (0.29599879, 0.19510429),   # 点3
    (3.43583260e-01, 2.02621853e-01),   # 点4
    (3.58996922e-01, 1.91649319e-01),   # 点5
    (3.60624377e-01, 1.94125019e-01),   # 点6
    (3.59137860e-01, 1.93969410e-01),    # 点7
    (3.59948756e-01, 2.00268266e-01),  # 点8
    (3.61622814e-01, 1.97353792e-01),  # 点9
    (0.35419998, 0.2011201) ,    # 点10
    ( 0.345262,0.20844932)
]
points_set4 = [
    (0.6, 0.2),  # 点1
    (6.47666725e-01, 1.76183238e-01),  # 点2
    (0.68380591, 0.21026352),  # 点3
    (7.08549938e-01, 2.45448648e-01),  # 点4
    (7.07245118e-01, 2.62777566e-01),   # 点5
    (7.20442383e-01, 2.88650718e-01),   # 点6
    (7.20142602e-01, 2.73055325e-01),   # 点7
    (7.26317086e-01, 2.71888822e-01),   # 点8
    (7.18872750e-01, 2.75090138e-01),   # 点9
    (0.70583233, 0.27957836),    # 点10
    (0.7084169,0.26893538)
]
points_set5 = [
    (0.2, 0.2),    # 点1
    (0.21559672,0.19970856),    # 点2
    (0.23119345,0.19941712),   # 点3
    (0.24679017,0.19912568),   # 点4
    (0.26238689,0.19883424),   # 点5
    (0.27798361,0.1985428),   # 点6
    (0.29358034,0.19825136),    # 点7
    (0.30917706,0.19795992),  # 点8
    (0.32477378,0.19766849),  # 点9
    (0.3403705,0.19737705) ,    # 点10
    (0.35596723,0.19708561)
]
points_set6 = [
    (0.6, 0.2),  # 点1
    (0.61063996,0.2072419 ),  # 点2
    (0.62127992,0.21448379),  # 点3
    (0.63191989,0.22172569),  # 点4
    (0.64255985,0.22896759),   # 点5
    (0.65319981,0.23620949),   # 点6
    (0.66383977,0.24345138),   # 点7
    (0.67447974,0.25069328),   # 点8
    (0.6851197 ,0.25793518),   # 点9
    (0.69575966,0.26517707),    # 点10
    (0.70639962,0.27241897)
]

# 设置高清晰度画布
plt.figure(figsize=(10, 5), dpi=300)
plt.xlim(0, 0.8)
plt.ylim(0, 0.4)

# 添加中间分隔线（x=0.4的垂直线）
plt.axvline(x=0.4, color='k', linestyle='-', alpha=0.3)

# ========== 定义全局起点和终点 ==========
start_points = [(0.2, 0.2), (0.6, 0.2)]  # 左侧起点和右侧起点
end_points = [
    (0.35596722590850943, 0.19708560662388847),  # 左侧终点
    (0.706399623307657, 0.2724189721243063)      # 右侧终点
]

# 定义颜色方案 - 三种不同方案
scheme_colors = ['#1f77b4', '#FF3030', '#2ca02c']  # 蓝色、鲜红色、绿色

# ========== 方案1 ==========
plt.plot(*zip(*points_set1), color=scheme_colors[0], linestyle='-', linewidth=1.5,
         alpha=0.9,marker='*')
plt.plot(*zip(*points_set2), color=scheme_colors[0], linestyle='-', linewidth=1.5,
         alpha=0.9, marker='*',label='TIRB')

# ========== 方案2 ==========（主方案，鲜艳红色）
plt.plot(*zip(*points_set3), color=scheme_colors[1], linestyle='-', linewidth=2.0,
         alpha=1.0,marker='^')
plt.plot(*zip(*points_set4), color=scheme_colors[1], linestyle='-', linewidth=2.0,
         alpha=1.0, label='Proposed',marker='^')

# ========== 方案3 ==========
plt.plot(*zip(*points_set5), color=scheme_colors[2], linestyle='-', linewidth=1.5,
         alpha=0.9,marker='v')
plt.plot(*zip(*points_set6), color=scheme_colors[2], linestyle='-', linewidth=1.5,
         alpha=0.9, label='LSD',marker='v')

# ========== 标记全局起点和终点 ==========
# 起点使用圆形标记
plt.scatter(*zip(*start_points), s=80, facecolors='none', edgecolors='#E6B800',
            marker='o', zorder=5, alpha=1.0, label='Start Point',linewidths=2)

# 终点使用方形标记
plt.scatter(*zip(*end_points), s=80, facecolors='none', edgecolors='#D885A3',
            marker='s', zorder=5, alpha=1.0, label='End Point',linewidths=2)

# ========== 在起点和终点添加文本标签 ==========
plt.text(start_points[0][0], start_points[0][1]-0.035, 'Initial ',
         fontsize=16, ha='center', fontweight='bold')
plt.text(start_points[1][0], start_points[1][1]-0.035, 'Initial ',
         fontsize=16, ha='center', fontweight='bold')

plt.text(end_points[0][0], end_points[0][1]+0.035, 'Optimal',
         fontsize=16, ha='center', fontweight='bold')
plt.text(end_points[1][0], end_points[1][1]+0.035, 'Optimal',
         fontsize=16, ha='center', fontweight='bold')

# ========== 设置图表标题和标签 ==========

plt.xlabel('X', fontsize=16)
plt.ylabel('Y', fontsize=16)

# 添加图例
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
           ncol=3, fancybox=True, shadow=False, fontsize=16)

# 添加精细网格
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
plt.tight_layout()
# plt.savefig('trajectory_plot.png', dpi=600, bbox_inches='tight')  # bbox_inches='tight'确保元素不被截断

# 显示图表
plt.show()



