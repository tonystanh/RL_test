import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from DQN import Net
import os

# ---- 你的环境与模型 ----
obstacles = [(0, 2), (0, 4), (2, 1), (3, 1), (3, 3), (4, 3), (3, 0)]
start_pos = (0, 0)
end_pos = (4, 4)
actions = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

model = Net()
model.load_state_dict(torch.load('DQN_module.pth', map_location='cpu'))
model.eval()

grid_size = 5
grid = np.zeros((grid_size, grid_size))
for obs in obstacles:
    grid[obs] = 1
grid[start_pos] = 2
grid[end_pos] = 3

# ---- 只创建一个窗口 ----
fig, ax = plt.subplots()
ax.set_xticks(range(grid_size))
ax.set_yticks(range(grid_size))
ax.set_xlim(-0.5, grid_size-1+0.5)
ax.set_ylim(-0.5, grid_size-1+0.5)
ax.invert_yaxis()  # (0,0) 在左上角

# 底图（障碍、起点、终点）
maze = np.zeros((grid_size, grid_size))
for x, y in obstacles:
    maze[x, y] = -1
maze[end_pos] = 2
maze[start_pos] = 1
cmap = colors.ListedColormap(['orange', 'white', 'green', 'blue'])  # 起点、空地、终点、(留给智能体用的颜色)
ax.imshow(maze, cmap=cmap, interpolation='nearest')

# 智能体的“可更新”标记（一个圆点）
agent_marker, = ax.plot([], [], marker='o', markersize=10, linestyle='None')

def draw_agent(pos):
    r, c = pos
    agent_marker.set_data([c], [r])
    # 关键：只更新一次窗口，不新建新窗
    plt.pause(0.2)  # 控制帧率；0.2秒/帧

# 初始位置
agent_pos = start_pos
draw_agent(agent_pos)

# ---- 推理循环（仅更新 marker）----
for step in range(20):
    state = torch.tensor(agent_pos, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q_values = model(state)

    action_idx = torch.argmax(q_values).item()
    dr, dc = actions[action_idx]
    new_pos = (agent_pos[0] + dr, agent_pos[1] + dc)

    if 0 <= new_pos[0] < grid_size and 0 <= new_pos[1] < grid_size and grid[new_pos] != 1:
        agent_pos = new_pos

    draw_agent(agent_pos)

    if agent_pos == end_pos:
        print(f"Agent reached the goal at step {step + 1}")
        break

# 让窗口保持打开（命令行运行时建议保留这句）
plt.show()
