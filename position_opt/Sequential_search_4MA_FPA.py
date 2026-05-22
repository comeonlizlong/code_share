import math

import numpy as np

from position_opt.MA_channel import channel_setting
from position_opt.beamforming_optimization import beamforming_get

np.random.seed(45)


class search_sequential(object):
    def __init__(self,M):
        self.lamda=0.1
        self.M=M
        self.num_MA=4
        self.num_User=2
        self.num_transmit_path=4
        self.P=math.pow(10, 20 / 10)
        self.noise_power=math.pow(10, -50 / 10)
        self.A_size=4*self.lamda
        self.distance=self.A_size/M
        self.rho=math.pow(10, -30 / 10)



        self.v_set=[]
        self.v0_set=[]
        self.v1_set=[]
        self.elevation_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User,self.num_transmit_path)
        )
        self.azimuth_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_User,self.num_transmit_path)
        )

        #优化波束成型
        self.beamforming=np.ones(self.num_MA)*math.sqrt(1/2*self.P/self.num_MA)

        self.dis_list = np.random.uniform(20, 100, size=self.num_User)
        self.beta =np.load("beta_MA_4_UR_2.npy")
        # for i in range(10):
        #     self.beta.append(self.generate_path_gains())

    # def beta_generator(self):
    #     list=[]
    #     for i in range(10):
    #         list.append(self.generate_path_gains())
    #     return list


    def generate_path_gains(self, alpha=2.8, L=16):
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
    #
    # def computer_rate(self,T):
    #     sum_value=0
    #     for i in range(10):
    #         channel=channel_setting(0.1, 4, 2, 4,T,self.elevation_AoA, self.azimuth_AoA,self.dis_list,self.beta[i])
    #         H=channel.make_channel()
    #         beamforming=beamforming_get(self.num_MA,self.num_User,self.num_transmit_path,H,self.noise_power)
    #         v_value,W,v1,v2=beamforming.solve_problem()
    #         sum_value+=v_value
    #     return sum_value

    def computer_rate(self,T):
        sum_value=0
        channel=channel_setting(0.1, 4, 2, 4,T,self.elevation_AoA, self.azimuth_AoA,self.dis_list,self.beta[0])
        H=channel.make_channel()
        beamforming=beamforming_get(self.num_MA,self.num_User,self.num_transmit_path,H,self.noise_power)
        v_value,W,v1,v2=beamforming.solve_problem()
        return v_value

    # def search(self):
    #     max_temp=np.zeros(3)
    #     temp=0
    #     T=np.zeros((2, self.num_MA))
    #     for i in range(self.M):
    #         for j in range(self.M):
    #             x=i*self.distance
    #             y=j*self.distance
    #             T[0,0]=x
    #             T[1,0]=y
    #             v_sum=self.computer_rate(T)
    #             if temp<v_sum:
    #                 temp=v_sum
    #                 max_temp[0]=x
    #                 max_temp[1]=y
    #                 max_temp[2]=v_sum
    #
    #             self.v_set.append(v_sum)
    #
    #     print(max_temp)

    def search(self):
        max_temp = np.zeros(9)  # 存储x1, y1, x2, y2, v_sum
        temp = 0
        T = np.zeros((2, self.num_MA))  # 确保self.num_MA=2
        x1 = 0 * self.distance
        y1 = 0 * self.distance
        T[0, 0] = x1
        T[1, 0] = y1
        for i2 in range(self.M):
            for j2 in range(self.M):
                x2 = i2 * self.distance+self.A_size
                y2 = j2 * self.distance
                T[0, 1] = x2
                T[1, 1] = y2
                for i3 in range(self.M):
                    for j3 in range(self.M):
                        x3 = i3 * self.distance
                        y3 = j3 * self.distance + self.A_size
                        T[0, 2] = x3
                        T[1, 2] = y3
                        for i4 in range(self.M):
                            for j4 in range(self.M):
                                x4 = i4 * self.distance + self.A_size
                                y4 = j4 * self.distance + self.A_size
                                T[0, 3] = x4
                                T[1, 3] = y4
                                v_sum = self.computer_rate(T)  # 注意原函数名可能拼写错误
                                if temp < v_sum:
                                    temp = v_sum
                                    max_temp[:8] = [x1, y1, x2, y2,x3,y3,x4,y4]
                                    max_temp[8] = v_sum
                                print("MA1:",x1, y1,"       MA2:", x2, y2,"       MA3:",x3, y3,"       MA4:", x4, y4,"   V:",v_sum)
                                self.v_set.append(v_sum)

        print(max_temp)

t=search_sequential(5)


# l=t.beta_generator()
# np.save("beta_MA_4_UR_2.npy",l)
# T=[5*0.04,5*0.04],[]
# t.search()
T = np.zeros((2,4))
T[0, 0] = 0.176377
T[1, 0] =  0.040986
T[0, 1] = 0.710132
T[1, 1] = 0.000000
T[0, 2] = 0.156125
T[1, 2] = 0.649904
T[0, 3] = 0.586080
T[1, 3] = 0.705833
print(t.computer_rate(T))

# np.save("MA=4_FPA",t.v_set)


