import math

import numpy as np
import torch

from trace_opt.MA_channel import channel_setting
from trace_opt.beamforming_optimization import beamforming_get

np.random.seed(45)

class Env_MA(object):
    def __init__(self,num_MA,num_user,transmit_path,transmit_power):

        self.T=10

        #初始化信道参数
        self.lamda = 0.1
        self.num_MA = num_MA
        self.num_user = num_user
        self.transmit_power = transmit_power
        self.transmit_path = transmit_path
        self.noise_power = math.pow(10, -50 / 10)
        self.A_size = 4 * self.lamda
        self.elevation_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_user, self.transmit_path)
        )
        self.azimuth_AoA = np.random.uniform(
            -np.pi / 2, np.pi / 2, (self.num_user, self.transmit_path)
        )
        self.dis_list = np.random.uniform(20, 100, size=self.num_user)
        self.beta =np.load("beta_MA_4_UR_2.npy")



        #MA目标位置
        self.target_MA =np.zeros((2, self.num_MA))
        # pwoer=20
        # self.target_MA[0, 0]=0.35596722590850943
        # self.target_MA[1, 0] =0.706399623307657
        # self.target_MA[0, 1] =0.19708560662388847
        # self.target_MA[1, 1] =0.2724189721243063
        # power=15
        # self.target_MA[0, 0]=0.283533
        # self.target_MA[1, 0] =0.627335
        # self.target_MA[0, 1] =0.261297
        # self.target_MA[1, 1] =0.400000
        #POWER=10
        self.target_MA[0, 0]=0.3553375854316315
        self.target_MA[1, 0] =0.7070518174333544
        self.target_MA[0, 1] =0.18075454075910866
        self.target_MA[1, 1] =0.27531227379670503
        # power=5
        # self.target_MA[0, 0]=0.2922346793852634
        # self.target_MA[1, 0] =0.7088107495065397
        # self.target_MA[0, 1] =0.28536849076446597
        # self.target_MA[1, 1] =0.2774834678260747
        # power=0
        # self.target_MA[0, 0]=0.2885610282567489
        # self.target_MA[1, 0] =0.4860188382750464
        # self.target_MA[0, 1] =0.25989433195746486
        # self.target_MA[1, 1] =0.4
        # #power=-5
        # self.target_MA[0, 0]=0.051546
        # self.target_MA[1, 0] =0.506858
        # self.target_MA[0, 1] =0.150873
        # self.target_MA[1, 1] =0.158575
        #power=-10
        # self.target_MA[0, 0]=0.2876727876599413
        # self.target_MA[1, 0] =0.4876217984707827
        # self.target_MA[0, 1] = 0.26149931291823353
        # self.target_MA[1, 1] =0.4
        # power=-15
        # self.target_MA[0, 0]=0.17095583907088324
        # self.target_MA[1, 0] =0.5472650453870567
        # self.target_MA[0, 1] = 0.05366451698539684
        # self.target_MA[1, 1] =0.3545965360082128
        # power=-20
        # self.target_MA[0, 0]=0.3247207677424466
        # self.target_MA[1, 0] =0.539763659021154
        # self.target_MA[0, 1] =0
        # self.target_MA[1, 1] =0.3418366659238662

        #MA移动最快速度
        self.max_speed=0.048
        self.min_dis=0.5*self.lamda

        self.action_dim=self.num_MA*2
        self.state_dim=self.action_dim*3+1


    def reset(self):
        self.episode_t=0
        self.done=False
        # 初始化MA位置 MA=4
        self.coordinate_MA=np.zeros((2, self.num_MA))
        self.coordinate_MA[0, 0]=0.2
        self.coordinate_MA[1, 0] =0.6
        self.coordinate_MA[0, 1] =0.2
        self.coordinate_MA[1, 1] =0.2
        self.channel = channel_setting(self.lamda, self.num_MA, self.num_user, self.transmit_path, self.coordinate_MA, self.elevation_AoA, self.azimuth_AoA, self.dis_list,self.beta[self.episode_t])
        self.H = self.channel.make_channel()
        self.beamforming=beamforming_get(self.num_MA,self.num_user,self.transmit_path,self.H,self.noise_power)
        v_value, W, v1, v2 = self.beamforming.solve_problem()
        speed = np.zeros(self.num_MA * 2)
        init_action = np.array([speed])
        self.done = False
        T=torch.tensor(self.T+1,dtype=torch.float)

        #状态空间包括：当前位置，加速度向量，剩余移动时间，目标点位置，
        coordinate_MA = torch.tensor(self.coordinate_MA, device='cuda', requires_grad=True)
        target_MA = torch.tensor(self.target_MA, device='cuda', requires_grad=True)
        action = torch.tensor(init_action, device='cuda', requires_grad=True)
        remaining_time=torch.tensor(T, device='cuda', requires_grad=True)


        def tensor_to_numpy(tensor):
            return tensor.detach().cpu().numpy()
        inputs=[
            tensor_to_numpy(coordinate_MA).reshape(-1),
            tensor_to_numpy(target_MA).reshape(-1),
            tensor_to_numpy(action).reshape(-1),
            tensor_to_numpy(remaining_time).reshape(-1),
        ]

        self.state=np.hstack(inputs)

        return self.state

    def step(self, action):
        reward=0

        action=action*self.max_speed
        # print("episode_t:",self.episode_t,"   action:",action)
        coordinate_MA=np.zeros((2, self.num_MA))
        coordinate_MA[0,0]=self.coordinate_MA[0, 0]+action[0]
        coordinate_MA[1,0]=self.coordinate_MA[1, 0]+action[2]
        coordinate_MA[0,1]=self.coordinate_MA[0, 1]+action[1]
        coordinate_MA[1,1]=self.coordinate_MA[1, 1]+action[3]
        self.coordinate_MA=coordinate_MA
        # print("episode_t:", self.episode_t, "   coordinate_MA:", coordinate_MA)
        if self.coordinate_MA[0,0]<0 or self.coordinate_MA[0,0]>0.4:
            reward =reward-50
        if self.coordinate_MA[1,0]<0.4 or self.coordinate_MA[1,0]>0.8:
            reward = reward - 50
        if self.coordinate_MA[0,1]<0 or self.coordinate_MA[0,1]>0.4:
            reward = reward - 50
        if self.coordinate_MA[1,1]<0 or self.coordinate_MA[1,1]>0.4:
            reward = reward - 50

        dis_reward=math.sqrt((self.target_MA[0,0]-self.coordinate_MA[0,0])**2+(self.target_MA[0,1]-self.coordinate_MA[0,1])**2)+math.sqrt((self.target_MA[1,1]-self.coordinate_MA[1,1])**2+(self.target_MA[1,0]-self.coordinate_MA[1,0])**2)

        reward=reward-dis_reward*500

        #检查两个天线是否满足最小间距要求
        dis=math.sqrt((self.coordinate_MA[0, 0]-self.coordinate_MA[1, 0])**2+(self.coordinate_MA[0, 1]-self.coordinate_MA[1, 1])**2)
        if dis<self.min_dis:
            reward=-50
        self.channel = channel_setting(self.lamda, self.num_MA, self.num_user, self.transmit_path, self.coordinate_MA, self.elevation_AoA, self.azimuth_AoA, self.dis_list,self.beta[self.episode_t])
        self.H = self.channel.make_channel()
        self.beamforming = beamforming_get(self.num_MA, self.num_user, self.transmit_path, self.H, self.noise_power)
        v_value, W, v1, v2 = self.beamforming.solve_problem()
        #10个时隙前往最优位置
        if self.episode_t==9:
            self.done=True
            print("Dis:  ", dis_reward)
            print("coordinate_MA:", coordinate_MA)



        reward=reward+v_value
        # if np.array_equal(self.coordinate_MA, self.target_MA):
        #     reward = reward + 100
        T = torch.tensor(self.T-self.episode_t, dtype=torch.float)

        # 状态空间包括：当前位置，加速度向量，剩余移动时间，目标点位置，
        coordinate_MA = torch.tensor(self.coordinate_MA, device='cuda', requires_grad=True)
        target_MA = torch.tensor(self.target_MA, device='cuda', requires_grad=True)
        action = torch.tensor(action, device='cuda', requires_grad=True)
        remaining_time = torch.tensor(T, device='cuda', requires_grad=True)


        def tensor_to_numpy(tensor):
            return tensor.detach().cpu().numpy()

        inputs = [
            tensor_to_numpy(coordinate_MA).reshape(-1),
            tensor_to_numpy(target_MA).reshape(-1),
            tensor_to_numpy(action).reshape(-1),
            tensor_to_numpy(remaining_time).reshape(-1),
        ]
        self.state = np.hstack(inputs)
        # print("迭代次数：",self.episode_t,"  reward:",reward)
        self.episode_t = 1 + self.episode_t

        return self.state, reward,self.done,None

    def close(self):
        pass

    def render(self,mode="human"):
        pass




