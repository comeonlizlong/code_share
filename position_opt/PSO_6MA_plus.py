import math
import numpy as np

from position_opt.MA_channel import channel_setting
from position_opt.beamforming_optimization import beamforming_get


class EnhancedPSOMAOptimizer6MA:
    def __init__(self, M, num_particles=80, max_iter=300, w_init=0.9, w_end=0.4,
                 c1_init=2.5, c1_end=0.5, c2_init=0.5, c2_end=2.5):
        # 基本参数初始化
        self.lamda = 0.1
        self.M = M
        self.num_MA = 6  # 6个MA
        self.num_User = 2
        self.num_transmit_path = 4
        self.P = math.pow(10, 20 / 10)
        self.noise_power = math.pow(10, -50 / 10)
        self.A_size = 4 * self.lamda
        self.distance = self.A_size / M
        self.rho = math.pow(10, -30 / 10)

        # PSO参数（调整为更适合6MA问题的参数）
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w_init = w_init
        self.w_end = w_end
        self.c1_init = c1_init
        self.c1_end = c1_end
        self.c2_init = c2_init
        self.c2_end = c2_end

        # 多样性控制参数（更严格的阈值）
        self.diversity_threshold = 0.15 * self.A_size
        self.reinitialization_ratio = 0.3

        # 收敛控制参数
        self.stagnation_threshold = 15
        self.improvement_tolerance = 1e-5

        # 初始化信道参数
        self.elevation_AoA = np.random.uniform(-np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path))
        self.azimuth_AoA = np.random.uniform(-np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path))
        self.dis_list = np.random.uniform(20, 100, size=self.num_User)
        self.beta = self.generate_path_gains(self.num_transmit_path)

        # 6个MA的搜索空间边界（基于您提供的范围）
        self.boundaries = [
            # MA1: x∈[0,A_size], y∈[0,A_size]
            {'x_min': 0, 'x_max': self.A_size, 'y_min': 0, 'y_max': self.A_size},
            # MA2: x∈[A_size,2*A_size], y∈[0,A_size]
            {'x_min': self.A_size, 'x_max': 2 * self.A_size, 'y_min': 0, 'y_max': self.A_size},
            # MA3: x∈[0,A_size], y∈[A_size,2*A_size]
            {'x_min': 0, 'x_max': self.A_size, 'y_min': self.A_size, 'y_max': 2 * self.A_size},
            # MA4: x∈[A_size,2*A_size], y∈[A_size,2*A_size]
            {'x_min': self.A_size, 'x_max': 2 * self.A_size, 'y_min': self.A_size, 'y_max': 2 * self.A_size},
            # MA5: x∈[2*A_size,3*A_size], y∈[0,A_size]
            {'x_min':0, 'x_max': self.A_size, 'y_min':2*self.A_size , 'y_max': 3*self.A_size},
            # MA6: x∈[2*A_size,3*A_size], y∈[A_size,2*A_size]
            {'x_min': self.A_size, 'x_max': 2 * self.A_size, 'y_min': 2*self.A_size, 'y_max': 3*self.A_size}
        ]

        self.min_MA_distance = 0.5 * self.lamda  # MA间最小距离约束

        # 初始化粒子群
        self.initialize_particles()

        # 初始化最优记录
        self.global_best_position = None
        self.global_best_value = -np.inf
        self.stagnation_counter = 0
        self.fitness_history = []
        self.diversity_history = []
        self.current_iteration = 0

    def generate_path_gains(self, L, alpha=2.8):
        """生成路径增益矩阵"""
        variances = self.rho * (self.dis_list ** -alpha) / L
        variances_expanded = np.expand_dims(variances, axis=-1)
        variances_expanded = np.repeat(variances_expanded, L, axis=-1)
        real_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
        imag_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
        return real_part + 1j * imag_part

    def initialize_particles(self):
        """改进的粒子初始化方法，考虑MA间距离约束"""
        # 每个粒子有12个维度 (x1,y1,x2,y2,...,x6,y6)
        self.particles = np.zeros((self.num_particles, 12))
        self.velocities = np.random.uniform(low=-self.distance, high=self.distance,
                                            size=(self.num_particles, 12))

        # 初始化第一个粒子（确保满足边界条件）
        for ma_idx in range(6):
            self.particles[0, 2 * ma_idx] = np.random.uniform(
                low=self.boundaries[ma_idx]['x_min'],
                high=self.boundaries[ma_idx]['x_max']
            )
            self.particles[0, 2 * ma_idx + 1] = np.random.uniform(
                low=self.boundaries[ma_idx]['y_min'],
                high=self.boundaries[ma_idx]['y_max']
            )

        # 初始化其余粒子，确保MA间距离约束
        for i in range(1, self.num_particles):
            valid = False
            attempts = 0
            while not valid and attempts < 100:
                candidate = np.zeros(12)
                for ma_idx in range(6):
                    candidate[2 * ma_idx] = np.random.uniform(
                        low=self.boundaries[ma_idx]['x_min'],
                        high=self.boundaries[ma_idx]['x_max']
                    )
                    candidate[2 * ma_idx + 1] = np.random.uniform(
                        low=self.boundaries[ma_idx]['y_min'],
                        high=self.boundaries[ma_idx]['y_max']
                    )

                # 检查所有MA对之间的距离约束（6MA有C(6,2)=15组约束）
                positions = [candidate[2 * i:2 * i + 2] for i in range(6)]
                valid = True
                for j in range(6):
                    for k in range(j + 1, 6):
                        distance = np.linalg.norm(positions[j] - positions[k])
                        if distance < self.min_MA_distance:
                            valid = False
                            break
                    if not valid:
                        break

                if valid:
                    self.particles[i] = candidate
                attempts += 1

            if not valid:  # 如果无法找到满足约束的解，随机生成（可能违反约束）
                for ma_idx in range(6):
                    self.particles[i, 2 * ma_idx] = np.random.uniform(
                        low=self.boundaries[ma_idx]['x_min'],
                        high=self.boundaries[ma_idx]['x_max']
                    )
                    self.particles[i, 2 * ma_idx + 1] = np.random.uniform(
                        low=self.boundaries[ma_idx]['y_min'],
                        high=self.boundaries[ma_idx]['y_max']
                    )

        self.personal_best_positions = self.particles.copy()
        self.personal_best_values = np.full(self.num_particles, -np.inf)

    def computer_rate(self, T):
        """计算速率（增加评估次数到15次）"""
        sum_value = 0
        eval_times = 10
        for _ in range(eval_times):
            channel = channel_setting(
                self.lamda, self.num_MA, self.num_User, self.num_transmit_path, T,
                self.elevation_AoA, self.azimuth_AoA, self.dis_list, self.beta
            )
            H = channel.make_channel()
            beamforming = beamforming_get(
                self.num_MA, self.num_User, self.num_transmit_path, H, self.noise_power
            )
            v_value, _, _, _ = beamforming.solve_problem()
            sum_value += v_value
        return sum_value   # 返回平均值

    def evaluate_particle(self, particle):
        """评估粒子适应度，添加约束惩罚"""
        # 检查所有MA对之间的距离约束（15组）
        positions = [particle[2 * i:2 * i + 2] for i in range(6)]
        penalty = 0

        for j in range(6):
            for k in range(j + 1, 6):
                distance = np.linalg.norm(positions[j] - positions[k])
                if distance < self.min_MA_distance:
                    penalty += (self.min_MA_distance - distance) * 1e6  # 动态惩罚项

        if penalty > 0:
            return -penalty  # 返回惩罚值

        # 评估正常适应度
        T = np.zeros((2, self.num_MA))
        for ma_idx in range(6):
            T[0, ma_idx] = particle[2 * ma_idx]
            T[1, ma_idx] = particle[2 * ma_idx + 1]

        try:
            return self.computer_rate(T)
        except Exception as e:
            print(f"Error evaluating particle: {e}")
            return -np.inf

    def calculate_diversity(self):
        """计算种群多样性（考虑高维空间）"""
        mean_position = np.mean(self.particles, axis=0)
        return np.mean(np.linalg.norm(self.particles - mean_position, axis=1))

    def adaptive_parameters(self):
        """自适应调整PSO参数（更平滑的变化曲线）"""
        progress = self.current_iteration / self.max_iter
        w = self.w_init * (1 - 0.5 * progress)  # 更平缓的惯性权重衰减
        c1 = self.c1_init * (1 - progress ** 0.8)  # 认知系数衰减
        c2 = self.c2_init + (self.c2_end - self.c2_init) * progress ** 1.2  # 社会系数增长
        return w, c1, c2

    def update_velocities(self, w, c1, c2):
        """更新速度（增加随机性）"""
        r1 = np.random.random((self.num_particles, 12))
        r2 = np.random.random((self.num_particles, 12))

        cognitive = c1 * r1 * (self.personal_best_positions - self.particles)
        social = c2 * r2 * (self.global_best_position - self.particles)

        # 增加随机扰动
        random_factor = 0.1 * np.random.normal(0, 1, (self.num_particles, 12))
        self.velocities = w * self.velocities + cognitive + social + random_factor

        # 动态速度限制（更宽松的限制）
        progress = self.current_iteration / self.max_iter
        max_velocity = self.distance * (2 - progress)  # 初期允许更大速度
        self.velocities = np.clip(self.velocities, -max_velocity, max_velocity)

    def update_positions(self):
        """更新位置，确保满足约束和边界条件"""
        self.particles += self.velocities

        # 应用边界约束
        for ma_idx in range(6):
            self.particles[:, 2 * ma_idx] = np.clip(
                self.particles[:, 2 * ma_idx],
                self.boundaries[ma_idx]['x_min'],
                self.boundaries[ma_idx]['x_max']
            )
            self.particles[:, 2 * ma_idx + 1] = np.clip(
                self.particles[:, 2 * ma_idx + 1],
                self.boundaries[ma_idx]['y_min'],
                self.boundaries[ma_idx]['y_max']
            )

        # 确保MA间距离约束（更高效的调整方法）
        for i in range(self.num_particles):
            positions = [self.particles[i, 2 * ma_idx:2 * ma_idx + 2] for ma_idx in range(6)]

            # 构建距离矩阵
            distance_matrix = np.zeros((6, 6))
            for j in range(6):
                for k in range(j + 1, 6):
                    distance_matrix[j, k] = np.linalg.norm(positions[j] - positions[k])
                    distance_matrix[k, j] = distance_matrix[j, k]

            # 找出违反约束的MA对
            violations = np.where(distance_matrix < self.min_MA_distance)
            violations = list(zip(violations[0], violations[1]))
            violations = [v for v in violations if v[0] < v[1]]  # 去除重复

            for j, k in violations:
                if distance_matrix[j, k] < 1e-10:  # 避免除以零
                    direction = np.random.rand(2)
                    direction /= np.linalg.norm(direction)
                else:
                    direction = (positions[k] - positions[j]) / distance_matrix[j, k]

                adjustment = (self.min_MA_distance - distance_matrix[j, k]) / 2

                # 更新位置（考虑边界约束）
                new_pos_j = positions[j] - adjustment * direction
                new_pos_k = positions[k] + adjustment * direction

                # 确保调整后的位置仍在边界内
                new_pos_j[0] = np.clip(new_pos_j[0], self.boundaries[j]['x_min'], self.boundaries[j]['x_max'])
                new_pos_j[1] = np.clip(new_pos_j[1], self.boundaries[j]['y_min'], self.boundaries[j]['y_max'])
                new_pos_k[0] = np.clip(new_pos_k[0], self.boundaries[k]['x_min'], self.boundaries[k]['x_max'])
                new_pos_k[1] = np.clip(new_pos_k[1], self.boundaries[k]['y_min'], self.boundaries[k]['y_max'])

                self.particles[i, 2 * j:2 * j + 2] = new_pos_j
                self.particles[i, 2 * k:2 * k + 2] = new_pos_k

    def update_personal_best(self):
        """并行化评估粒子（实际实现可能需要多进程）"""
        for i in range(self.num_particles):
            current_value = self.evaluate_particle(self.particles[i])
            if current_value > self.personal_best_values[i]:
                self.personal_best_values[i] = current_value
                self.personal_best_positions[i] = self.particles[i].copy()

    def update_global_best(self):
        """更新全局最优（增加精英保留）"""
        best_index = np.argmax(self.personal_best_values)
        current_best_value = self.personal_best_values[best_index]

        if current_best_value > self.global_best_value:
            self.global_best_value = current_best_value
            self.global_best_position = self.personal_best_positions[best_index].copy()
            self.stagnation_counter = 0  # 重置停滞计数器
        else:
            self.stagnation_counter += 1

    def maintain_diversity(self):
        """增强的多样性保持机制"""
        diversity = self.calculate_diversity()
        if diversity < self.diversity_threshold:
            # 重新初始化30%的粒子（保留前10%的精英）
            num_reinit = int(self.reinitialization_ratio * self.num_particles)
            elite_size = int(0.1 * self.num_particles)

            # 按适应度排序
            sorted_indices = np.argsort(self.personal_best_values)[::-1]

            # 选择要重新初始化的粒子（排除精英）
            candidates = [i for i in range(self.num_particles) if i not in sorted_indices[:elite_size]]
            indices = np.random.choice(candidates, min(num_reinit, len(candidates)), replace=False)

            for idx in indices:
                # 在全局最优附近进行扰动初始化
                perturbation = np.random.normal(0, self.distance / 2, 12)
                candidate = self.global_best_position + perturbation

                # 确保满足边界条件
                for ma_idx in range(6):
                    candidate[2 * ma_idx] = np.clip(
                        candidate[2 * ma_idx],
                        self.boundaries[ma_idx]['x_min'],
                        self.boundaries[ma_idx]['x_max']
                    )
                    candidate[2 * ma_idx + 1] = np.clip(
                        candidate[2 * ma_idx + 1],
                        self.boundaries[ma_idx]['y_min'],
                        self.boundaries[ma_idx]['y_max']
                    )

                # 确保满足距离约束
                positions = [candidate[2 * i:2 * i + 2] for i in range(6)]
                valid = True
                for j in range(6):
                    for k in range(j + 1, 6):
                        if np.linalg.norm(positions[j] - positions[k]) < self.min_MA_distance:
                            valid = False
                            break
                    if not valid:
                        break

                if valid:
                    self.particles[idx] = candidate
                else:
                    # 如果扰动后不满足约束，完全随机初始化
                    for ma_idx in range(6):
                        self.particles[idx, 2 * ma_idx] = np.random.uniform(
                            low=self.boundaries[ma_idx]['x_min'],
                            high=self.boundaries[ma_idx]['x_max']
                        )
                        self.particles[idx, 2 * ma_idx + 1] = np.random.uniform(
                            low=self.boundaries[ma_idx]['y_min'],
                            high=self.boundaries[ma_idx]['y_max']
                        )

    def local_search(self, best_particle):
        """增强的局部搜索（带自适应步长）"""
        search_scale = self.distance * (0.5 + 0.3 * np.random.rand())  # 随机步长
        candidate = best_particle + np.random.normal(0, search_scale, 12)

        # 确保满足边界条件
        for ma_idx in range(6):
            candidate[2 * ma_idx] = np.clip(
                candidate[2 * ma_idx],
                self.boundaries[ma_idx]['x_min'],
                self.boundaries[ma_idx]['x_max']
            )
            candidate[2 * ma_idx + 1] = np.clip(
                candidate[2 * ma_idx + 1],
                self.boundaries[ma_idx]['y_min'],
                self.boundaries[ma_idx]['y_max']
            )

        # 确保满足距离约束
        positions = [candidate[2 * i:2 * i + 2] for i in range(6)]
        for j in range(6):
            for k in range(j + 1, 6):
                distance = np.linalg.norm(positions[j] - positions[k])
                if distance < self.min_MA_distance:
                    direction = (positions[k] - positions[j]) / (distance + 1e-10)
                    adjustment = (self.min_MA_distance - distance) / 2
                    candidate[2 * j:2 * j + 2] -= adjustment * direction
                    candidate[2 * k:2 * k + 2] += adjustment * direction

        # 评估候选解
        candidate_value = self.evaluate_particle(candidate)
        if candidate_value > self.global_best_value:
            return candidate, candidate_value
        return best_particle, self.global_best_value

    def optimize(self):
        """主优化过程（增加更多监控指标）"""
        # 初始化个人最佳
        for i in range(self.num_particles):
            self.personal_best_values[i] = self.evaluate_particle(self.particles[i])

        # 初始化全局最佳
        self.update_global_best()
        print(f"Initial best value: {self.global_best_value:.4f}")

        # 主循环
        for self.current_iteration in range(self.max_iter):
            # 自适应参数调整
            w, c1, c2 = self.adaptive_parameters()

            # 更新速度和位置
            self.update_velocities(w, c1, c2)
            self.update_positions()

            # 评估粒子并更新个人最佳
            self.update_personal_best()

            # 更新全局最佳
            prev_best = self.global_best_value
            self.update_global_best()

            # 局部搜索增强（后期增加频率）
            if self.current_iteration % max(3, 10 - int(self.current_iteration / 30)) == 0:
                self.global_best_position, self.global_best_value = self.local_search(
                    self.global_best_position
                )

            # 多样性维护
            if self.current_iteration % 5 == 0:
                self.maintain_diversity()

            # 记录历史数据
            self.fitness_history.append(self.global_best_value)
            self.diversity_history.append(self.calculate_diversity())

            # 打印信息
            if (self.current_iteration + 1) % 10 == 0:
                print(f"Iteration {self.current_iteration + 1}: Best Value = {self.global_best_value:.4f}")
                print(f"Positions: ")
                for ma_idx in range(6):
                    print(
                        f"MA{ma_idx + 1}({self.global_best_position[2 * ma_idx]:.4f}, {self.global_best_position[2 * ma_idx + 1]:.4f})")
                print(f"Diversity: {self.diversity_history[-1]:.4f}")
                print("-" * 50)

            # 早停机制
            if self.stagnation_counter >= self.stagnation_threshold:
                print(f"Early stopping at iteration {self.current_iteration + 1} due to stagnation.")
                break

        return self.global_best_position, self.global_best_value


if __name__ == "__main__":
    np.random.seed(42)  # 固定随机种子便于复现

    # 初始化优化器（调整参数）
    optimizer = EnhancedPSOMAOptimizer6MA(
        M=10,
        num_particles=80,  # 增加粒子数量
        max_iter=300,  # 增加迭代次数
        w_init=0.95,  # 更高的初始惯性权重
        w_end=0.2,  # 更低的最终惯性权重
        c1_init=3.0,  # 更强的认知学习
        c1_end=0.3,
        c2_init=0.3,  # 初期较弱的社会学习
        c2_end=3.0  # 后期更强的社会学习
    )

    # 运行优化
    best_positions, best_value = optimizer.optimize()

    # 保存结果
    # np.save("enhanced_pso_6ma_fitness.npy", optimizer.fitness_history)
    # np.save("enhanced_pso_6ma_diversity.npy", optimizer.diversity_history)

    print("\nFinal Results:")
    print(f"Best Value: {best_value:.6f}")
    for ma_idx in range(6):
        print(f"MA{ma_idx + 1} Position: ({best_positions[2 * ma_idx]:.6f}, {best_positions[2 * ma_idx + 1]:.6f})")