import math
import numpy as np

from position_opt.MA_channel import channel_setting
from position_opt.beamforming_optimization import beamforming_get


class EnhancedPSOMAOptimizer4MA:
    def __init__(self, M, num_particles=50, max_iter=200, w_init=0.9, w_end=0.4,
                 c1_init=2.5, c1_end=0.5, c2_init=0.5, c2_end=2.5):
        # 基本参数初始化
        self.lamda = 0.1
        self.M = M
        self.num_MA = 4  # 修改为4个MA
        self.num_User = 2
        self.num_transmit_path = 4  # 修改为4条路径
        self.P = math.pow(10, 20 / 10)
        self.noise_power = math.pow(10, -50 / 10)
        self.A_size = 4 * self.lamda
        self.distance = self.A_size / M
        self.rho = math.pow(10, -30 / 10)

        # PSO参数
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w_init = w_init
        self.w_end = w_end
        self.c1_init = c1_init
        self.c1_end = c1_end
        self.c2_init = c2_init
        self.c2_end = c2_end

        # 多样性控制参数
        self.diversity_threshold = 0.1 * self.A_size
        self.reinitialization_ratio = 0.2

        # 收敛控制参数
        self.stagnation_threshold = 10
        self.improvement_tolerance = 1e-4

        # 初始化信道参数
        self.elevation_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path)
        )
        self.azimuth_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path)
        )
        self.dis_list = np.random.uniform(20, 100, size=self.num_User)

        # 修改为生成4x4的beta矩阵
        # self.beta = self.generate_path_gains(self.num_transmit_path)
        self.beta=np.load("beta_MA_4_UR_2.npy")
        # 设置4个MA的搜索空间边界
        # MA1: x∈[0,A_size], y∈[0,A_size]
        self.x_min_MA1 = 0
        self.x_max_MA1 = self.A_size
        self.y_min_MA1 = 0
        self.y_max_MA1 = self.A_size

        # MA2: x∈[A_size,2*A_size], y∈[0,A_size]
        self.x_min_MA2 = self.A_size
        self.x_max_MA2 = self.A_size * 2
        self.y_min_MA2 = 0
        self.y_max_MA2 = self.A_size

        # MA3: x∈[0,A_size], y∈[A_size,2*A_size]
        self.x_min_MA3 = 0
        self.x_max_MA3 = self.A_size
        self.y_min_MA3 = self.A_size
        self.y_max_MA3 = self.A_size * 2

        # MA4: x∈[A_size,2*A_size], y∈[A_size,2*A_size]
        self.x_min_MA4 = self.A_size
        self.x_max_MA4 = self.A_size * 2
        self.y_min_MA4 = self.A_size
        self.y_max_MA4 = self.A_size * 2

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
        # 生成实部
        real_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
        # 生成虚部
        imag_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
        # 组合成复数
        beta = real_part + 1j * imag_part
        return beta

    def initialize_particles(self):
        """改进的粒子初始化方法，考虑MA间距离约束和不同的坐标范围"""
        # 每个粒子现在有8个维度 (x1,y1,x2,y2,x3,y3,x4,y4)
        self.particles = np.zeros((self.num_particles, 8))
        self.velocities = np.random.uniform(
            low=-self.distance, high=self.distance,
            size=(self.num_particles, 8)
        )

        # 初始化第一个粒子
        self.particles[0, :2] = np.random.uniform(  # MA1
            low=[self.x_min_MA1, self.y_min_MA1],
            high=[self.x_max_MA1, self.y_max_MA1]
        )
        self.particles[0, 2:4] = np.random.uniform(  # MA2
            low=[self.x_min_MA2, self.y_min_MA2],
            high=[self.x_max_MA2, self.y_max_MA2]
        )
        self.particles[0, 4:6] = np.random.uniform(  # MA3
            low=[self.x_min_MA3, self.y_min_MA3],
            high=[self.x_max_MA3, self.y_max_MA3]
        )
        self.particles[0, 6:8] = np.random.uniform(  # MA4
            low=[self.x_min_MA4, self.y_min_MA4],
            high=[self.x_max_MA4, self.y_max_MA4]
        )

        # 初始化其余粒子，确保MA间距离约束
        for i in range(1, self.num_particles):
            valid = False
            attempts = 0
            while not valid and attempts < 100:
                # 为每个MA生成位置
                ma1 = np.random.uniform(
                    low=[self.x_min_MA1, self.y_min_MA1],
                    high=[self.x_max_MA1, self.y_max_MA1]
                )
                ma2 = np.random.uniform(
                    low=[self.x_min_MA2, self.y_min_MA2],
                    high=[self.x_max_MA2, self.y_max_MA2]
                )
                ma3 = np.random.uniform(
                    low=[self.x_min_MA3, self.y_min_MA3],
                    high=[self.x_max_MA3, self.y_max_MA3]
                )
                ma4 = np.random.uniform(
                    low=[self.x_min_MA4, self.y_min_MA4],
                    high=[self.x_max_MA4, self.y_max_MA4]
                )
                candidate = np.concatenate([ma1, ma2, ma3, ma4])

                # 检查所有MA对之间的距离约束
                positions = [ma1, ma2, ma3, ma4]
                valid = True
                for j in range(len(positions)):
                    for k in range(j + 1, len(positions)):
                        distance = np.linalg.norm(positions[j] - positions[k])
                        if distance < self.min_MA_distance:
                            valid = False
                            break
                    if not valid:
                        break

                if valid:
                    self.particles[i] = candidate
                attempts += 1

            if not valid:
                # 如果无法找到满足约束的解，随机生成
                self.particles[i, :2] = np.random.uniform(  # MA1
                    low=[self.x_min_MA1, self.y_min_MA1],
                    high=[self.x_max_MA1, self.y_max_MA1]
                )
                self.particles[i, 2:4] = np.random.uniform(  # MA2
                    low=[self.x_min_MA2, self.y_min_MA2],
                    high=[self.x_max_MA2, self.y_max_MA2]
                )
                self.particles[i, 4:6] = np.random.uniform(  # MA3
                    low=[self.x_min_MA3, self.y_min_MA3],
                    high=[self.x_max_MA3, self.y_max_MA3]
                )
                self.particles[i, 6:8] = np.random.uniform(  # MA4
                    low=[self.x_min_MA4, self.y_min_MA4],
                    high=[self.x_max_MA4, self.y_max_MA4]
                )

        self.personal_best_positions = self.particles.copy()
        self.personal_best_values = np.full(self.num_particles, -np.inf)  # 初始化为负无穷

    def computer_rate(self, T):
        """计算速率"""
        sum_value = 0
        for i in range(10):
            channel = channel_setting(
                self.lamda, self.num_MA, self.num_User, self.num_transmit_path, T,
                self.elevation_AoA, self.azimuth_AoA,
                self.dis_list, self.beta[i]
            )
            H = channel.make_channel()
            beamforming = beamforming_get(
                self.num_MA, self.num_User,
                self.num_transmit_path, H, self.noise_power
            )
            v_value, W, v1, v2 = beamforming.solve_problem()
            sum_value += v_value
        return sum_value   # 返回平均值
    # def computer_rate(self, T):
    #     """计算速率"""
    #
    #
    #     channel = channel_setting(
    #         self.lamda, self.num_MA, self.num_User, self.num_transmit_path, T,
    #         self.elevation_AoA, self.azimuth_AoA,
    #         self.dis_list, self.beta
    #     )
    #     H = channel.make_channel()
    #     beamforming = beamforming_get(
    #         self.num_MA, self.num_User,
    #         self.num_transmit_path, H, self.noise_power
    #     )
    #     v_value, W, v1, v2 = beamforming.solve_problem()
    #     return v_value   # 返回平均值

    def evaluate_particle(self, particle):
        """评估粒子适应度，添加约束惩罚"""
        # 检查所有MA对之间的距离约束
        positions = [
            particle[:2],  # MA1
            particle[2:4],  # MA2
            particle[4:6],  # MA3
            particle[6:8]  # MA4
        ]

        for j in range(len(positions)):
            for k in range(j + 1, len(positions)):
                distance = np.linalg.norm(positions[j] - positions[k])
                if distance < self.min_MA_distance:
                    return -np.inf  # 违反距离约束，施加惩罚

        # 评估正常适应度
        T = np.zeros((2, self.num_MA))
        T[0, 0] = particle[0]  # MA1 x
        T[1, 0] = particle[1]  # MA1 y
        T[0, 1] = particle[2]  # MA2 x
        T[1, 1] = particle[3]  # MA2 y
        T[0, 2] = particle[4]  # MA3 x
        T[1, 2] = particle[5]  # MA3 y
        T[0, 3] = particle[6]  # MA4 x
        T[1, 3] = particle[7]  # MA4 y

        try:
            return self.computer_rate(T)
        except Exception as e:
            print(f"Error evaluating particle: {e}")
            return -np.inf

    def calculate_diversity(self):
        """计算种群多样性"""
        mean_position = np.mean(self.particles, axis=0)
        diversity = np.mean(np.linalg.norm(self.particles - mean_position, axis=1))
        return diversity

    def adaptive_parameters(self):
        """自适应调整PSO参数"""
        progress = self.current_iteration / self.max_iter
        w = self.w_init - (self.w_init - self.w_end) * progress
        c1 = self.c1_init - (self.c1_init - self.c1_end) * progress
        c2 = self.c2_init + (self.c2_end - self.c2_init) * progress
        return w, c1, c2

    def update_velocities(self, w, c1, c2):
        """更新速度"""
        r1 = np.random.random((self.num_particles, 8))
        r2 = np.random.random((self.num_particles, 8))

        cognitive = c1 * r1 * (self.personal_best_positions - self.particles)
        social = c2 * r2 * (self.global_best_position - self.particles)

        self.velocities = w * self.velocities + cognitive + social

        # 动态速度限制
        progress = self.current_iteration / self.max_iter
        max_velocity = self.distance * (1 + 2 * (1 - progress))
        self.velocities = np.clip(self.velocities, -max_velocity, max_velocity)

    def update_positions(self):
        """更新位置，确保满足约束和不同的坐标范围"""
        self.particles += self.velocities

        # 边界约束 - MA1
        self.particles[:, 0] = np.clip(self.particles[:, 0], self.x_min_MA1, self.x_max_MA1)  # MA1 x
        self.particles[:, 1] = np.clip(self.particles[:, 1], self.y_min_MA1, self.y_max_MA1)  # MA1 y

        # 边界约束 - MA2
        self.particles[:, 2] = np.clip(self.particles[:, 2], self.x_min_MA2, self.x_max_MA2)  # MA2 x
        self.particles[:, 3] = np.clip(self.particles[:, 3], self.y_min_MA2, self.y_max_MA2)  # MA2 y

        # 边界约束 - MA3
        self.particles[:, 4] = np.clip(self.particles[:, 4], self.x_min_MA3, self.x_max_MA3)  # MA3 x
        self.particles[:, 5] = np.clip(self.particles[:, 5], self.y_min_MA3, self.y_max_MA3)  # MA3 y

        # 边界约束 - MA4
        self.particles[:, 6] = np.clip(self.particles[:, 6], self.x_min_MA4, self.x_max_MA4)  # MA4 x
        self.particles[:, 7] = np.clip(self.particles[:, 7], self.y_min_MA4, self.y_max_MA4)  # MA4 y

        # 确保MA间距离约束
        for i in range(self.num_particles):
            positions = [
                self.particles[i, :2],  # MA1
                self.particles[i, 2:4],  # MA2
                self.particles[i, 4:6],  # MA3
                self.particles[i, 6:8]  # MA4
            ]

            # 检查所有MA对之间的距离
            for j in range(len(positions)):
                for k in range(j + 1, len(positions)):
                    distance = np.linalg.norm(positions[j] - positions[k])
                    if distance < self.min_MA_distance:
                        # 调整位置以满足约束
                        direction = (positions[k] - positions[j]) / (distance + 1e-10)
                        adjustment = (self.min_MA_distance - distance) / 2

                        # 更新位置
                        self.particles[i, j * 2] -= adjustment * direction[0]
                        self.particles[i, j * 2 + 1] -= adjustment * direction[1]
                        self.particles[i, k * 2] += adjustment * direction[0]
                        self.particles[i, k * 2 + 1] += adjustment * direction[1]

                        # 调整后再次检查边界
                        # MA1
                        self.particles[i, 0] = np.clip(self.particles[i, 0], self.x_min_MA1, self.x_max_MA1)
                        self.particles[i, 1] = np.clip(self.particles[i, 1], self.y_min_MA1, self.y_max_MA1)
                        # MA2
                        self.particles[i, 2] = np.clip(self.particles[i, 2], self.x_min_MA2, self.x_max_MA2)
                        self.particles[i, 3] = np.clip(self.particles[i, 3], self.y_min_MA2, self.y_max_MA2)
                        # MA3
                        self.particles[i, 4] = np.clip(self.particles[i, 4], self.x_min_MA3, self.x_max_MA3)
                        self.particles[i, 5] = np.clip(self.particles[i, 5], self.y_min_MA3, self.y_max_MA3)
                        # MA4
                        self.particles[i, 6] = np.clip(self.particles[i, 6], self.x_min_MA4, self.x_max_MA4)
                        self.particles[i, 7] = np.clip(self.particles[i, 7], self.y_min_MA4, self.y_max_MA4)

    def update_personal_best(self):
        """更新个体最优"""
        for i in range(self.num_particles):
            current_value = self.evaluate_particle(self.particles[i])
            if current_value > self.personal_best_values[i]:
                self.personal_best_values[i] = current_value
                self.personal_best_positions[i] = self.particles[i].copy()

    def update_global_best(self):
        """更新全局最优"""
        best_index = np.argmax(self.personal_best_values)
        current_best_value = self.personal_best_values[best_index]

        if current_best_value > self.global_best_value:
            self.global_best_value = current_best_value
            self.global_best_position = self.personal_best_positions[best_index].copy()

    def maintain_diversity(self):
        """多样性保持机制，考虑不同的坐标范围"""
        diversity = self.calculate_diversity()
        if diversity < self.diversity_threshold:
            # 重新初始化部分粒子
            num_reinit = int(self.reinitialization_ratio * self.num_particles)
            indices = np.random.choice(self.num_particles, num_reinit, replace=False)

            for idx in indices:
                if idx != np.argmax(self.personal_best_values):  # 不重新初始化最佳粒子
                    # 为每个MA生成位置
                    ma1 = np.random.uniform(
                        low=[self.x_min_MA1, self.y_min_MA1],
                        high=[self.x_max_MA1, self.y_max_MA1]
                    )
                    ma2 = np.random.uniform(
                        low=[self.x_min_MA2, self.y_min_MA2],
                        high=[self.x_max_MA2, self.y_max_MA2]
                    )
                    ma3 = np.random.uniform(
                        low=[self.x_min_MA3, self.y_min_MA3],
                        high=[self.x_max_MA3, self.y_max_MA3]
                    )
                    ma4 = np.random.uniform(
                        low=[self.x_min_MA4, self.y_min_MA4],
                        high=[self.x_max_MA4, self.y_max_MA4]
                    )
                    self.particles[idx] = np.concatenate([ma1, ma2, ma3, ma4])

                    # 确保MA间距离约束
                    positions = [ma1, ma2, ma3, ma4]
                    for j in range(len(positions)):
                        for k in range(j + 1, len(positions)):
                            distance = np.linalg.norm(positions[j] - positions[k])
                            if distance < self.min_MA_distance:
                                direction = (positions[k] - positions[j]) / (distance + 1e-10)
                                adjustment = (self.min_MA_distance - distance) / 2
                                self.particles[idx, j * 2] -= adjustment * direction[0]
                                self.particles[idx, j * 2 + 1] -= adjustment * direction[1]
                                self.particles[idx, k * 2] += adjustment * direction[0]
                                self.particles[idx, k * 2 + 1] += adjustment * direction[1]

    def local_search(self, best_particle):
        """在最佳粒子周围进行局部搜索，考虑不同的坐标范围"""
        search_scale = self.distance * 0.5
        candidate = best_particle + np.random.uniform(-search_scale, search_scale, 8)

        # 确保满足边界约束
        # MA1
        candidate[0] = np.clip(candidate[0], self.x_min_MA1, self.x_max_MA1)
        candidate[1] = np.clip(candidate[1], self.y_min_MA1, self.y_max_MA1)
        # MA2
        candidate[2] = np.clip(candidate[2], self.x_min_MA2, self.x_max_MA2)
        candidate[3] = np.clip(candidate[3], self.y_min_MA2, self.y_max_MA2)
        # MA3
        candidate[4] = np.clip(candidate[4], self.x_min_MA3, self.x_max_MA3)
        candidate[5] = np.clip(candidate[5], self.y_min_MA3, self.y_max_MA3)
        # MA4
        candidate[6] = np.clip(candidate[6], self.x_min_MA4, self.x_max_MA4)
        candidate[7] = np.clip(candidate[7], self.y_min_MA4, self.y_max_MA4)

        # 确保MA间距离约束
        positions = [
            candidate[:2],  # MA1
            candidate[2:4],  # MA2
            candidate[4:6],  # MA3
            candidate[6:8]  # MA4
        ]

        for j in range(len(positions)):
            for k in range(j + 1, len(positions)):
                distance = np.linalg.norm(positions[j] - positions[k])
                if distance < self.min_MA_distance:
                    direction = (positions[k] - positions[j]) / (distance + 1e-10)
                    adjustment = (self.min_MA_distance - distance) / 2
                    candidate[j * 2] -= adjustment * direction[0]
                    candidate[j * 2 + 1] -= adjustment * direction[1]
                    candidate[k * 2] += adjustment * direction[0]
                    candidate[k * 2 + 1] += adjustment * direction[1]

        # 评估候选解
        candidate_value = self.evaluate_particle(candidate)
        if candidate_value > self.global_best_value:
            return candidate, candidate_value
        return best_particle, self.global_best_value

    def optimize(self):
        """主优化过程"""
        # 初始化个人最佳
        for i in range(self.num_particles):
            self.personal_best_values[i] = self.evaluate_particle(self.particles[i])

        # 初始化全局最佳
        self.update_global_best()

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

            # 检查改进
            if abs(self.global_best_value - prev_best) < self.improvement_tolerance:
                self.stagnation_counter += 1
            else:
                self.stagnation_counter = 0

            # 局部搜索增强
            if self.current_iteration % 5 == 0:  # 每5次迭代进行一次局部搜索
                self.global_best_position, self.global_best_value = self.local_search(
                    self.global_best_position
                )

            # 多样性维护
            self.maintain_diversity()

            # 记录历史数据
            self.fitness_history.append(self.global_best_value)
            self.diversity_history.append(self.calculate_diversity())

            # 打印信息
            print(f"Iteration {self.current_iteration + 1}: Best Value = {self.global_best_value:.4f}")
            print(f"Positions: ")
            print(f"MA1({self.global_best_position[0]:.4f}, {self.global_best_position[1]:.4f})")
            print(f"MA2({self.global_best_position[2]:.4f}, {self.global_best_position[3]:.4f})")
            print(f"MA3({self.global_best_position[4]:.4f}, {self.global_best_position[5]:.4f})")
            print(f"MA4({self.global_best_position[6]:.4f}, {self.global_best_position[7]:.4f})")
            print(f"Diversity: {self.diversity_history[-1]:.4f}")

            # 早停机制
            if self.stagnation_counter >= self.stagnation_threshold:
                print(f"Early stopping at iteration {self.current_iteration + 1} due to stagnation.")
                break

        return self.global_best_position, self.global_best_value


if __name__ == "__main__":
    np.random.seed(45)

    # 初始化优化器
    optimizer = EnhancedPSOMAOptimizer4MA(
        M=20,
        num_particles=30,
        max_iter=100,
        w_init=0.9,
        w_end=0.4,
        c1_init=2.5,
        c1_end=0.5,
        c2_init=0.5,
        c2_end=2.5
    )

    # 运行优化
    best_positions, best_value = optimizer.optimize()

    # 保存结果
    # np.save("enhanced_pso_4ma_fitness.npy", optimizer.fitness_history)
    # np.save("enhanced_pso_4ma_diversity.npy", optimizer.diversity_history)

    print("\nFinal Results:")
    print(f"Best Value: {best_value:.6f}")
    print(f"MA1 Position: ({best_positions[0]:.6f}, {best_positions[1]:.6f})")
    print(f"MA2 Position: ({best_positions[2]:.6f}, {best_positions[3]:.6f})")
    print(f"MA3 Position: ({best_positions[4]:.6f}, {best_positions[5]:.6f})")
    print(f"MA4 Position: ({best_positions[6]:.6f}, {best_positions[7]:.6f})")