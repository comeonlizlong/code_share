import math
import numpy as np

from position_opt.MA_channel import channel_setting
from position_opt.beamforming_optimization import beamforming_get


class PSOMAOptimizer:
    def __init__(self, M, num_particles=50, max_iter=100, w=0.7, c1=1.5, c2=1.5):
        self.lamda = 0.1
        self.M = M
        self.num_MA = 2
        self.num_User = 2
        self.num_transmit_path = 4
        self.P = math.pow(10, 20 / 10)
        self.noise_power = math.pow(10, -50 / 10)
        self.A_size = 4 * self.lamda
        self.distance = self.A_size / M
        self.rho = math.pow(10, -30 / 10)

        # PSO parameters
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = w  # inertia weight
        self.c1 = c1  # cognitive parameter
        self.c2 = c2  # social parameter

        # Initialize channel parameters
        self.elevation_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path)
        )
        self.azimuth_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User, self.num_transmit_path)
        )
        self.dis_list = np.random.uniform(20, 100, size=self.num_User)
        self.beta = np.load("beta_MA_4_UR_2.npy")

        # Search space boundaries
        # MA1 boundaries
        self.x_min_MA1 = 0
        self.x_max_MA1 = self.A_size
        self.y_min_MA1 = 0
        self.y_max_MA1 = self.A_size

        # MA2 boundaries (different from MA1)
        self.x_min_MA2 = self.A_size  # MA2 starts at A_size
        self.x_max_MA2 = self.A_size * 2  # MA2 ends at A_size*2
        self.y_min_MA2 = 0
        self.y_max_MA2 = self.A_size

        # Initialize particles with different ranges for MA1 and MA2
        self.particles = np.zeros((self.num_particles, 4))
        self.velocities = np.random.uniform(
            low=-self.distance, high=self.distance,
            size=(self.num_particles, 4)
        )

        # Initialize particles with MA1 in [0, A_size] and MA2 in [A_size, A_size*2]
        for i in range(self.num_particles):
            self.particles[i, :2] = np.random.uniform(
                low=[self.x_min_MA1, self.y_min_MA1],
                high=[self.x_max_MA1, self.y_max_MA1]
            )
            self.particles[i, 2:] = np.random.uniform(
                low=[self.x_min_MA2, self.y_min_MA2],
                high=[self.x_max_MA2, self.y_max_MA2]
            )

        # Initialize personal best
        self.personal_best_positions = self.particles.copy()
        self.personal_best_values = np.zeros(self.num_particles)

        # Initialize global best
        self.global_best_position = None
        self.global_best_value = -np.inf

        # Initialize fitness history
        self.fitness_history = []

    def generate_path_gains(self, L,alpha=2.8 ):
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
    def computer_rate(self, T):
        sum_value = 0
        for i in range(10):
            channel = channel_setting(
                0.1, 2, 2, self.num_transmit_path, T,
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
        return sum_value

    # def computer_rate(self, T):
    #
    #
    #     channel = channel_setting(
    #         0.1, 2, 2, self.num_transmit_path, T,
    #         self.elevation_AoA, self.azimuth_AoA,
    #         self.dis_list, self.beta[0]
    #     )
    #     H = channel.make_channel()
    #     beamforming = beamforming_get(
    #         self.num_MA, self.num_User,
    #         self.num_transmit_path, H, self.noise_power
    #     )
    #     v_value, W, v1, v2 = beamforming.solve_problem()
    #
    #     return v_value

    def evaluate_particle(self, particle):
        # Reshape particle position to MA positions format
        T = np.zeros((2, self.num_MA))
        T[0, 0] = particle[0]  # MA1 x
        T[1, 0] = particle[1]  # MA1 y
        T[0, 1] = particle[2]  # MA2 x
        T[1, 1] = particle[3]  # MA2 y
        return self.computer_rate(T)

    def update_personal_best(self):
        for i in range(self.num_particles):
            current_value = self.evaluate_particle(self.particles[i])
            if current_value > self.personal_best_values[i]:
                self.personal_best_values[i] = current_value
                self.personal_best_positions[i] = self.particles[i].copy()

    def update_global_best(self):
        best_index = np.argmax(self.personal_best_values)
        current_best_value = self.personal_best_values[best_index]

        if current_best_value > self.global_best_value:
            self.global_best_value = current_best_value
            self.global_best_position = self.personal_best_positions[best_index].copy()

    def update_velocities(self):
        r1 = np.random.random((self.num_particles, 4))
        r2 = np.random.random((self.num_particles, 4))

        cognitive = self.c1 * r1 * (self.personal_best_positions - self.particles)
        social = self.c2 * r2 * (self.global_best_position - self.particles)

        self.velocities = (self.w * self.velocities + cognitive + social)

        # Limit velocities to prevent too large steps
        max_velocity = self.distance * 2
        self.velocities = np.clip(self.velocities, -max_velocity, max_velocity)

    def update_positions(self):
        self.particles += self.velocities

        # Apply different boundary constraints for MA1 and MA2
        # MA1 boundaries
        self.particles[:, 0] = np.clip(self.particles[:, 0], self.x_min_MA1, self.x_max_MA1)  # MA1 x
        self.particles[:, 1] = np.clip(self.particles[:, 1], self.y_min_MA1, self.y_max_MA1)  # MA1 y

        # MA2 boundaries
        self.particles[:, 2] = np.clip(self.particles[:, 2], self.x_min_MA2, self.x_max_MA2)  # MA2 x
        self.particles[:, 3] = np.clip(self.particles[:, 3], self.y_min_MA2, self.y_max_MA2)  # MA2 y

    def optimize(self):
        # Initialize personal best
        for i in range(self.num_particles):
            self.personal_best_values[i] = self.evaluate_particle(self.particles[i])

        # Initialize global best
        self.update_global_best()

        # Main optimization loop
        for iteration in range(self.max_iter):
            self.update_velocities()
            self.update_positions()
            self.update_personal_best()
            self.update_global_best()

            # Record best fitness for this iteration
            self.fitness_history.append(self.global_best_value)

            print(f"Iteration {iteration + 1}: Best Value = {self.global_best_value}")
            print(f"Best Positions: MA1({self.global_best_position[0]:.4f}, {self.global_best_position[1]:.4f}), "
                  f"MA2({self.global_best_position[2]:.4f}, {self.global_best_position[3]:.4f})")

        return self.global_best_position, self.global_best_value


# Usage example
if __name__ == "__main__":
    np.random.seed(45)

    # Initialize PSO optimizer
    pso_optimizer = PSOMAOptimizer(M=20, num_particles=30, max_iter=30)

    # Run optimization
    best_positions, best_value = pso_optimizer.optimize()

    # Save results
    # np.save("power_0_pso_8.npy", pso_optimizer.fitness_history)

    print("\nFinal Results:")
    print(f"Best Value: {best_value}")
    print(f"MA1 Position: ({best_positions[0]}, {best_positions[1]})")
    print(f"MA2 Position: ({best_positions[2]}, {best_positions[3]})")