from turtledemo.penrose import start

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.colors as colors
#定义环境参数
grid_size = 5
obstacles=[(0,2),(0,4),(2,1),(3,1),(3,3),(4,3),(3,0)]
start_pos=(0,0)
end_pos=(4,4)
actions=[(-1,0),(1,0),(0,-1),(0,1),(0,0)]#上，下，左，右，原地
#初始化Q
Q = np.zeros((25, 5))
#定义学习参数
epsilon = 0.1
alpha = 0.1
gamma = 0.9
episodes_num=10000#迭代次数
action_map = np.full((grid_size, grid_size), -1, dtype=int)
reward_list = []
steps_list = []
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
def decide_action(state):
    if random.random() < epsilon:
        return random.randint( 0, len(actions)-1 )
    else:
        return np.argmax(Q[state, :])
def trans_state(pos):
    return pos[0] * grid_size + pos[1]
def plot_episode(reward_list,steps_list):
    plt.figure(figsize=(12, 6))
    # 奖励的变化
    plt.subplot(1, 2, 1)
    plt.plot(reward_list)
    plt.title("Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    # 步数的变化
    plt.subplot(1, 2, 2)
    plt.plot(steps_list)
    plt.title("Steps per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Steps")
    plt.tight_layout()
    plt.show()
#########################main
for i in range(episodes_num):
    state_pos=start_pos
    total_reward = 0
    steps = 0
    while state_pos != end_pos:
        state = trans_state(state_pos)
        action_move=decide_action(state)
        (next_state_pos, reward) = get_reward_and_pos(state_pos, action_move)
        next_state = trans_state(next_state_pos)
        next_action_move=decide_action(next_state)
        print(state, action_move, next_state, next_action_move, reward)
        Q[state, action_move]=Q[state, action_move]-alpha*(Q[state, action_move]-(reward+gamma*Q[next_state,next_action_move]))
        state_pos=next_state_pos
        total_reward += reward
        steps += 1
    reward_list.append(total_reward)
    steps_list.append(steps)
for i in range(grid_size):
    for j in range(grid_size):
       action_map[i,j]=np.argmax(Q[i*5+j, :])
print(Q)
plot_maze(action_map)
plot_episode(reward_list,steps_list)