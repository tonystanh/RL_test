from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
from matplotlib import pyplot as plt, colors


#定义环境参数
class ExperiencePool:
    def __init__(self,capacity):
        self.memory=deque(maxlen=capacity)
    def push(self, state, action, reward, next_state):
        self.memory.append((
            torch.as_tensor(state, dtype=torch.float32),
            torch.as_tensor(action, dtype=torch.long),
            torch.as_tensor(reward, dtype=torch.float32),
            torch.as_tensor(next_state, dtype=torch.float32)
        ))
class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.linear1=nn.Linear(2,128)

        self.linear3=nn.Linear(128,5)
    def forward(self,x):
        x = torch.relu(self.linear1(x))
        #x = torch.relu(self.linear2(x))
        x = self.linear3(x)
        return x
def get_reward_and_pos(state_pos,action_move):
    next_state_pos = (state_pos[0] + actions[action_move][0], state_pos[1] + actions[action_move][1])
    if next_state_pos[0]<0 or next_state_pos[0]>=grid_size or next_state_pos[1]<0 or next_state_pos[1]>=grid_size:
        return state_pos,-1
    elif next_state_pos[0]==end_pos[0] and next_state_pos[1]==end_pos[1]:
        return next_state_pos,1
    elif next_state_pos in obstacles:
        return state_pos,-1
    else:
        return next_state_pos,0
def decide_action():
        return random.randint(0, len(actions) - 1)
def plot_maze(action_map):
    maze = np.zeros((grid_size, grid_size))
    for x, y in obstacles:
        maze[x, y] = -1
    maze[end_pos] = 2
    maze[start_pos] = 1
    cmap = colors.ListedColormap(['orange', 'white', 'green', 'blue'])
    plt.imshow(maze, cmap=cmap, origin='upper')
    for i in range(grid_size):
        for j in range(grid_size):
            if maze[i, j] != -1 and i+j !=8:
                action = action_map[i, j]
                if action == 0:
                    plt.text(j, i, "↑", ha="center", va="center", fontsize=12, color="red")  # 上
                elif action == 1:
                    plt.text(j, i, "↓", ha="center", va="center", fontsize=12, color="red")  # 下
                elif action == 2:
                    plt.text(j, i, "←", ha="center", va="center", fontsize=12, color="red")  # 左
                elif action == 3:
                    plt.text(j, i, "→", ha="center", va="center", fontsize=12, color="red")  # 右
                elif action == 4:
                    plt.text(j, i, "•", ha="center", va="center", fontsize=12, color="red")  # 原地
    plt.text(4, 4, "•", ha="center", va="center", fontsize=12, color="red")  # 原地
    plt.show()
def train():
    batch=random.sample(buffer.memory,batch_size)
    states = torch.stack([b[0] for b in batch]).to(device)
    actions = torch.stack([b[1] for b in batch]).to(device)
    rewards = torch.stack([b[2] for b in batch]).to(device)
    next_states = torch.stack([b[3] for b in batch]).to(device)
    actions = actions.unsqueeze(1)
    q_pre=Online_Net.forward(states).gather(1,actions).squeeze(1)
    q_target=Target_Net.forward(next_states).max(dim=1).values
    target=rewards+gamma*q_target
    loss=criterion(q_pre,target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
#########################main
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    grid_size = 5
    obstacles = [(0, 2), (0, 4), (2, 1), (3, 1), (3, 3), (4, 3), (3, 0)]
    start_pos = (0, 0)
    end_pos = (4, 4)
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # 上，下，左，右，原地
    buffer = ExperiencePool(10000)
    batch_size = 32
    # 初始化Q
    # 定义学习参数
    alpha = 0.001
    gamma = 0.9
    episodes_num = 1000# 迭代次数
    Online_Net = Net().to(device)
    Target_Net = Net().to(device)
    optimizer = optim.Adam(Online_Net.parameters(), lr=alpha)
    criterion = nn.MSELoss().to(device)
    for i in range(episodes_num):
        state_pos=start_pos
        while state_pos != end_pos:
            action_move=decide_action()
            (next_state_pos, reward) = get_reward_and_pos(state_pos, action_move)
            #print(state, action_move, next_state, next_action_move, reward)
            #Q[state, action_move]=Q[state, action_move]-alpha*(Q[state, action_move]-(reward+gamma*np.max(Q[next_state,:])))
            buffer.push(state_pos, action_move, reward, next_state_pos)
            state_pos =next_state_pos
    time=0
    for j in range(5000):
        train()
        time+=1
        if time%10==0:
            with torch.no_grad():
                Target_Net.load_state_dict(Online_Net.state_dict())

    #############################################
    x=[]
    x = torch.tensor(x).to(device)
    for a in range(grid_size):
        for b in range(grid_size):
            state1 = torch.tensor([a, b], dtype=torch.float32,device=device).unsqueeze(0)
            action = torch.argmax(Online_Net(state1))
            x = torch.cat((x, action.unsqueeze(0)))
    print(torch.reshape(x,[grid_size,grid_size]))
    torch.save(Online_Net.state_dict(), 'DQN_module2.pth')
    plot_maze(torch.reshape(x,[grid_size,grid_size]))
