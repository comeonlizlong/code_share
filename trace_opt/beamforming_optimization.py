import math

import numpy as np
import cvxpy as cp
from position_opt.MA_channel import channel_setting


class beamforming_get(object):
    def __init__(self,num_MA,num_User,num_transmit_path,H,noise_power):
        self.num_MA = num_MA
        # self.T=np.zeros((2, self.num_MA))
        # self.T[0, :] = 0.2
        # self.T[1, :] = 0.2

        self.num_User=num_User
        self.num_transmit_path=num_transmit_path
        # self.rho = math.pow(10, -30 / 10)
        self.P_max=math.pow(10, 20/ 10)
        #
        # self.beamforming1 = np.random.randn(self.num_User, self.num_MA) * 0.1
        # self.beamforming1 = self.beamforming1 / np.linalg.norm(self.beamforming1) * np.sqrt(self.P_max)

        self.noise_power=noise_power
        self.H = H
        #总功率约束
        H0 = self.H[0].reshape(-1, 1)
        H1 = self.H[1].reshape(-1, 1)
        U, S, _ = np.linalg.svd(np.hstack([H0, H1]))
        self.beamforming = U[:, :self.num_User] * np.sqrt(self.P_max / self.num_User)
        self.beamforming=self.beamforming.T
        # self.y_init = self.compute_y(self.beamforming)


        # self.elevation_AoA = elevation_AoA
        # self.azimuth_AoA =azimuth_AoA
        #
        # self.dis_list = np.random.uniform(20, 100, size=self.num_User)
        # self.beta = beta
        # self.rho = math.pow(10, -30 / 10)
        # channel=channel_setting(0.1, self.num_MA, self.num_User, self.num_transmit_path,self.T,self.elevation_AoA, self.azimuth_AoA,self.dis_list,self.beta)


    # def generate_path_gains(self, alpha=2.8, L=4):
    #     variances = self.rho * (self.dis_list ** -alpha) / L
    #     variances_expanded = np.expand_dims(variances, axis=-1)
    #     variances_expanded = np.repeat(variances_expanded, L, axis=-1)
    #     # 生成实部
    #     real_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
    #     # 生成虚部
    #     imag_part = np.random.normal(0, np.sqrt(variances_expanded / 2))
    #     # 组合成复数
    #     beta = real_part + 1j * imag_part
    #
    #     return beta

    def solve_problem(self):
        momentum = 0.3  # 动量因子

        prev_W = self.beamforming.copy()
        pi=[0.5,0.5]
        W=self.beamforming
        count=0
        momentum = max(0.5 * (1 - count/200), 0.01)  # 随迭代次数衰减
        v_list=[]
        v0_list=[]
        v1_list=[]
        threshold = 1e-4
        v_value=0
        v0_value=0
        v1_value=0
        while count<10000:
            rho=self.solve_rho(pi,W)
            pi=self.solve_pi(rho,W)
            A,B=self.A_and_B_generate(rho,pi)
            W=self.cvx_solve_W(A,B)
            W = W.reshape(self.num_User, self.num_MA)
            W = momentum * prev_W + (1 - momentum) * W
            prev_W = W.copy()
            # print("rho:",rho)
            # print("pi:",pi)

            v0,v1=self.compute_y(W)
            v0_list.append(v0)
            v1_list.append(v1)
            current_value=v0+v1
            v_list.append(current_value)

            if count > 0:
                # 计算两次迭代结果的差值
                diff = abs(current_value - v_list[count - 1])
                if diff < threshold:
                    v_value=current_value
                    v0_value=v0
                    v1_value=v1
                    # print(v_list)
                    np.save("v_list1",v_list)
                    break
            count += 1
            # print("count=",count,"    value:",current_value)
            # 添加矩阵诊断
            # print(f"  A矩阵范数: {np.linalg.norm(A):.2e}")
            # print(f"  B矩阵范数: {np.linalg.norm(B):.2e}")
            # print(f"  W矩阵范数: {np.linalg.norm(W):.2e} (最大允许: {np.sqrt(self.P_max):.2e})")
            # 添加异常值检测
            if np.any(np.isnan(W)):
                print("检测到NaN值，终止迭代！")
                break
        return v_value,W,v0_value,v1_value


    def compute_y(self,W):
        H0 = self.H[0].reshape(-1, 1)
        H1 = self.H[1].reshape(-1, 1)
        w0=W[0,:].reshape(-1,1)
        w1=W[1,:].reshape(-1,1)
        l1=np.linalg.norm(H0.T @ w0)
        l2=np.linalg.norm(H0.T @ w1)
        l3=np.linalg.norm(H1.T @ w1)
        l4=np.linalg.norm(H1.T @ w0)
        # print("l1,l2,l3,l4:",l1,l2,l3,l4)
        V0=math.log(1+(np.linalg.norm(H0.T @ w0))/(np.linalg.norm(H0.T @ w1) + self.noise_power))
        V1=math.log(1+(np.linalg.norm(H1.T @ w1))/(np.linalg.norm(H1.T @ w0) + self.noise_power))

        return V0,V1


    def A_and_B_generate(self,rho,pi):
        B=[]
        H0=self.H[0].reshape(-1,1)
        H1=self.H[1].reshape(-1,1)
        b0=2*math.sqrt(1+rho[0])*pi[0]*H0.T
        b1=2*math.sqrt(1+rho[1])*pi[1]*H1.T
        l0=(np.abs(pi[0])**2)*(H0 @ H0.T)
        l1=(np.abs(pi[1])**2)*(H1 @ H1.T)
        L=l0+l1
        A = np.kron(np.eye(self.num_User), L)
        B=np.concatenate((b0, b1), axis=1)
        # print(f"A矩阵特征值范围: {np.linalg.eigvalsh(A)[[0, -1]]}")
        # print(f"B矩阵范数: {np.linalg.norm(B)}")
        return A,B


    def solve_pi(self, rho, W):
        pi = []
        H0 = self.H[0].reshape(-1, 1)
        H1 = self.H[1].reshape(-1, 1)
        w0 = W[0, :].reshape(-1, 1)
        w1 = W[1, :].reshape(-1, 1)
        epsilon = 1e-8  # 防止除以零
        # 计算pi0
        numerator = np.sqrt(1 + rho[0]) * (H0.T @ w0)
        denominator = np.linalg.norm(H0.T @ w1) + self.noise_power + epsilon
        pi0 = numerator / denominator
        # 计算pi1
        numerator = np.sqrt(1 + rho[1]) * (H1.T @ w1)
        denominator = np.linalg.norm(H1.T @ w0) + self.noise_power + epsilon
        pi1 = numerator / denominator
        pi.extend([pi0, pi1])
        return pi

    def cvx_solve_W(self, A_input, B):


        # 构造厄米特矩阵
        A = 0.5 * (A_input + A_input.conj().T)
        # 计算特征值确保正定性
        # 增强特征值分析
        eigvals = np.linalg.eigh(A.astype(np.float64))[0]
        min_eig = np.min(eigvals)
        # print(f"[矩阵诊断] 最小特征值: {min_eig:.2e}")

        # # 动态自适应正则化
        reg = max(1e-6, -min_eig * 1.1) if min_eig < 0 else 0  # 仅补偿负特征值
        A += reg * np.eye(A.shape[0])
        # print(f"应用正则化量 {reg:.1e}")

        # 动态正则化
        # reg = max(0.0, 1e-4 - min_eig) if min_eig < 1e-4 else 0.0
        reg = max(1e-6, -min_eig * 1.1) if min_eig < 0 else 0
        A += reg * np.eye(A.shape[0])

        # 确保B为2D数组
        B = np.array(B).reshape(1, -1)

        # 定义优化变量
        W = cp.Variable((self.num_User * self.num_MA, 1), complex=True)

        # 构造目标函数
        objective = cp.Maximize(
            2 * cp.real(B @ W)-cp.real(cp.quad_form(W, A))
        )

        # 总功率约束（确保单位为线性功率）
        constraints = [
            cp.sum_squares(cp.vec(W)) <= self.P_max
        ]

        # 使用ECOS求解器
        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.ECOS,
                       abstol=1e-6,
                       reltol=1e-6,
                       max_iters=1000)
        except cp.SolverError:
            try:
                prob.solve(solver=cp.SCS,
                           eps=1e-4,
                           use_indirect=True)
            except:
                raise RuntimeError("所有求解器均失败")

            # 安全返回值处理
        if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            print(f"优化失败，使用安全返回值. 状态: {prob.status}")
            return np.zeros((self.num_User * self.num_MA, 1), dtype=complex)  # 确保形状正确
        # print(f"实际使用功率: {np.linalg.norm(W.value) ** 2:.2f} (最大允许: {self.P_max:.2f})")
        return W.value
    ###################################################################################
    def solve_rho(self, pi, W):
        rho = []
        H0 = self.H[0].reshape(-1, 1)
        H1 = self.H[1].reshape(-1, 1)
        w0 = W[0, :].reshape(-1, 1)
        w1 = W[1, :].reshape(-1, 1)
        # 使用绝对值确保s0和s1非负
        s0 = np.abs(np.real(pi[0] * (H0.T @ w0)))
        s1 = np.abs(np.real(pi[1] * (H1.T @ w1)))
        # 添加参数截断
        s0 = np.clip(s0, 1e-8, 1e2)  # 限制在合理范围
        s1 = np.clip(s1, 1e-8, 1e2)
        rho0 = (s0 ** 2 + s0 * np.sqrt(s0 ** 2 + 4+ 1e-8)) / 2
        rho1 = (s1 ** 2 + s1 * np.sqrt(s1 ** 2 + 4+ 1e-8)) / 2
        return [np.clip(rho0, 0, 50), np.clip(rho1, 0, 50)]

        # def solve_rho(self,pi,W):
    #     rho=[]
    #     H0=self.H[0].reshape(-1,1)
    #     H1=self.H[1].reshape(-1,1)
    #     w0=W[0,:].reshape(-1,1)
    #     w1=W[1,:].reshape(-1,1)
    #     s0=np.real(pi[0]*(H0.T@w0))
    #     s1=np.real(pi[1]*(H1.T@w1))
    #     rho0=(s0*s0+s0*math.sqrt(s0*s0+4))/2
    #     rho1=(s1*s1+s1*math.sqrt(s1*s1+4))/2
    #     rho.append(rho0)
    #     rho.append(rho1)
    #     return rho
    #
    #
    #
    # def solve_pi(self,rho,W):
    #     pi=[]
    #     H0=self.H[0].reshape(-1,1)
    #     H1=self.H[1].reshape(-1,1)
    #     w0=W[0,:].reshape(-1,1)
    #     w1=W[1,:].reshape(-1,1)
    #     l1=math.sqrt(1+rho[0])*(H0.T@w0)
    #     l2=np.linalg.norm(H0.T@ w1) + self.noise_power
    #     pi0=l1/l2
    #
    #     l3=math.sqrt(1+rho[1])*(H1.T@w1)
    #     l4=np.linalg.norm(H1.T @ w0) + self.noise_power
    #     pi1=l3/l4
    #
    #     pi.append(pi0)
    #     pi.append(pi1)
    #     return pi
    #
    # def cvx_solve_W(self, A_input, B):
    #     # ============== 正定性增强 ==============
    #     A = 0.5 * (A_input + A_input.conj().T)
    #     # 加强正则化项，确保严格正定
    #     min_eig = np.min(np.real(np.linalg.eigvals(A)))
    #     if min_eig < 1e-8:  # 检测最小特征值
    #         reg = max(1e-6, -min_eig + 1e-6)  # 动态调整正则化量
    #         A += reg * np.eye(A.shape[0])
    #
    #     # ============== 维度验证 ==============
    #     assert B.shape == (1, self.num_User * self.num_MA), \
    #         f"B shape {B.shape} 不匹配，应为 (1, {self.num_User * self.num_MA})"
    #
    #     # ============== 优化问题重构 ==============
    #     W = cp.Variable((self.num_User * self.num_MA, 1), complex=True)
    #
    #     # 分解目标函数
    #     quad_term = cp.real(cp.quad_form(W, A))  # 二次项
    #     linear_term = -2 * cp.real(B @ W)  # 线性项
    #
    #     # 显式声明DCP性质
    #     objective = cp.Minimize(quad_term + linear_term)
    #
    #     constraints = [
    #         cp.norm(W) ** 2 <= self.P_max,
    #     ]
    #
    #     # ============== 求解器配置 ==============
    #     try:
    #         prob = cp.Problem(objective, constraints)
    #         prob.solve(solver=cp.SCS,
    #                    verbose=True,
    #                    eps=1e-4,
    #                    max_iters=10000)
    #     except cp.error.SolverError:
    #         # 尝试备用求解器
    #         prob.solve(solver=cp.ECOS, verbose=True)
    #
    #     if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
    #         raise RuntimeError(f"优化失败: {prob.status}")
    #
    #     return W.value

    #目前数组的维度都正常，晚上编写凸优化部分代码
    # def cvx_solve_W(self,A_input,B):
    #     #正定性保证
    #     # A = 0.5 * (A_input + A_input.conj().T) + 1e-50 * np.eye(A_input.shape[0])
    #     # print(A.shape)
    #     # 优化变量
    #     W=cp.Variable((self.num_User*self.num_MA,1), complex=True)
    #     # print(B.shape)
    #
    #     objective = cp.Minimize(
    #         cp.real(cp.quad_form(W, A)) - 2 * cp.real(B @ W)
    #     )
    #
    #     # 约束条件
    #     # 构造约束条件
    #     constraints = [
    #         # 发射功率约束 (W^H W <= Ps_max)
    #         cp.norm(W) ** 2 <= self.P_max,
    #     ]
    #     # 求解问题
    #     prob = cp.Problem(objective, constraints)
    #     prob.solve(solver=cp.SCS, verbose=True, eps=1e-3)  # 使用SCS求解器低精度模式
    #
    #     if prob.status != cp.OPTIMAL:
    #         raise ValueError("优化失败，状态: " + prob.status)
    #
    #     return W.value



#
# b=beamforming()
# b.solve_problem()

# print(b.beamforming)
# b.cvx_problem()