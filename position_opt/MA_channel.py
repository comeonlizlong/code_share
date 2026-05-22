import cmath
import math

import numpy as np

np.random.seed(1)

class channel_setting:
    def __init__(self,lamda,num_MA,num_User,num_transmit_path,T,elevation_AoA,azimuth_AoA,dis_list,beta):
        self.lamda = lamda
        self.mindis=self.lamda/2
        self.num_MA=num_MA
        self.num_User=num_User
        self.num_transmit_path=num_transmit_path

        # self.T=np.ones((2, self.num_MA))
        self.T = T

        self.d_min=20
        self.d_max=100
        self.dis_list=dis_list

        # self.rho=10 ** (-30 / 10) * 1e-3


        # [[0. 0. 0. 0.]
        #  [0. 0. 0. 0.]]

        #[[ 0.95131129  1.2333699   0.86462832 -1.3466399 ]
        # [ 0.14949525 -0.53488979  0.44246799 -1.33688743]]
        # self.elevation_AoA = np.random.uniform(
        #     -np.pi / 2, np.pi / 2, (self.num_User,self.num_transmit_path)
        # )
        # self.azimuth_AoA = np.random.uniform(
        #     -np.pi / 2, np.pi / 2, (self.num_User,self.num_transmit_path)
        # )
        self.elevation_AoA=elevation_AoA
        self.azimuth_AoA=azimuth_AoA

        self.beta=beta


    def phase_difference_computation(self,k,p,n):
        x=self.T[0,n]
        y=self.T[1,n]
        phase_difference=2 * math.pi/self.lamda*(x*math.sin(self.elevation_AoA[k,p])*math.cos(self.azimuth_AoA[k,p])+y*math.cos(self.elevation_AoA[k,p]))
        return phase_difference

    def array_response(self,k,p):
        array_list=[]
        for i in range(self.num_MA):
            # t1=self.phase_difference_computation(k, p, i)
            array_list.append(cmath.exp(1j * self.phase_difference_computation(k, p, i)))
        return np.array(array_list)

    def make_channel(self):
        H=[]
        for k in range(self.num_User):
            h=np.zeros(self.num_MA)
            for p in range(self.num_transmit_path):
                list=self.beta[k,p]*self.array_response(k,p)
                h=h+list
            H.append(h)
        H=np.array(H)
        # print(H)
        return H



#
# l=channel_setting(0.1,1,2,4,np.ones((2, 4)))
# H=l.make_channel()
# np.save("H_42.npy",H)

# print(l.elevation_AoA)
# print(l.elevation_AoA[1,2])
