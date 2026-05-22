import math

import numpy as np

from trace_opt.MA_channel import channel_setting
from trace_opt.beamforming_optimization import beamforming_get

np.random.seed(45)

class fast_move:
    def __init__(self,):
        self.lamda=0.1
        self.num_MA=2
        self.num_user=2
        self.transmit_path=4
        self.max=0.048
        self.elevation_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_user, self.transmit_path)
        )
        self.azimuth_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_user, self.transmit_path)
        )
        self.dis_list = np.random.uniform(20, 100, size=self.num_user)
        self.beta =np.load("beta_MA_4_UR_2.npy")
        self.episode_t=0
        self.noise_power=math.pow(10, -50 / 10)

        self.target_MA=np.zeros((2, 2))
        self.target_MA[0, 0]=0.35596722590850943
        self.target_MA[1, 0] =0.706399623307657
        self.target_MA[0, 1] =0.19708560662388847
        self.target_MA[1, 1] =0.2724189721243063

        self.coordinate_MA=np.zeros((2, 2))
        self.coordinate_MA[0, 0]=0.2
        self.coordinate_MA[1, 0] =0.6
        self.coordinate_MA[0, 1] =0.2
        self.coordinate_MA[1, 1] =0.2



    def com(self):
        point1_x=(self.target_MA[0, 0]-self.coordinate_MA[0, 0])/10
        point1_y=(self.target_MA[0, 1]-self.coordinate_MA[0, 1])/10
        point2_x=(self.target_MA[1, 0]-self.coordinate_MA[1, 0])/10
        point2_y=(self.target_MA[1, 1]-self.coordinate_MA[1, 1])/10
        list=[]
        sum=0
        for i in range(10):
            self.coordinate_MA[0, 0] = 0.2+point1_x*(i+1)
            self.coordinate_MA[1, 0] = 0.6+point2_x*(i+1)
            self.coordinate_MA[0, 1] = 0.2+point1_y*(i+1)
            self.coordinate_MA[1, 1] = 0.2+point2_y*(i+1)
            self.channel = channel_setting(self.lamda, self.num_MA, self.num_user, self.transmit_path, self.coordinate_MA,
                                       self.elevation_AoA, self.azimuth_AoA, self.dis_list, self.beta[i])
            self.H = self.channel.make_channel()
            self.beamforming = beamforming_get(self.num_MA, self.num_user, self.transmit_path, self.H, self.noise_power)
            v_value, W, v1, v2 = self.beamforming.solve_problem()
            list.append(v_value)
            sum=sum+v_value
            print(self.coordinate_MA)
        # print(self.coordinate_MA)
        # print("list",list)
        # print("sum",sum)


l=fast_move()
l.com()