import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from matplotlib import font_manager

# 设置中文字体
font_path = "C:\\Windows\\Fonts\\msyh.ttc"  # 适用于 Windows
prop = font_manager.FontProperties(fname=font_path)

# 更新 matplotlib 配置
plt.rcParams['font.family'] = prop.get_name()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ============= 环境参数 =============
SPACE_SIZE = 30  # 空间大小
MAX_VELOCITY = 3.0  # 最大速度
COLLISION_THRESHOLD = 3  # 碰撞阈值
MAX_STEPS = 1024 # 每回合最大步数
TARGET_COUNT = 1  # 需要找到的目标数量

# ============= PPO参数 =============
GAMMA = 0.99  # 折扣因子
LAMBDA = 0.95  # GAE参数
EPSILON = 0.2  # PPO裁剪参数
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
EPOCHS = 10
NUM_EPISODES =1000


# ============= PPO神经网络 =============
class ActorCritic(nn.Module):
    def __init__(self, state_dim=6, action_dim=3, hidden_dim=64):
        super(ActorCritic, self).__init__()

        # Actor网络
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        # Critic网络
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # 动作标准差（可学习）
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        action_mean = self.actor(state)
        value = self.critic(state)
        return action_mean, value

    def get_action(self, state):
        # 获取动作均值和价值
        action_mean, value = self.forward(state)

        # 获取标准差，并限制其最小值和最大值
        action_std = torch.exp(self.log_std)  # 基于可学习的log_std获得标准差
        action_std = torch.clamp(action_std, min=1e-6, max=MAX_VELOCITY)
        # 使用Normal分布生成动作
        dist = Normal(action_mean, action_std)  # 基于动作均值和标准差生成分布
        action = dist.sample()  # 从分布中采样

        action_log_prob = dist.log_prob(action).sum(dim=-1)  # 计算log概率

        # 限制动作范围
        action = torch.clamp(action, -MAX_VELOCITY, MAX_VELOCITY)
        if torch.isnan(action).any():
            print("Warning: NaN detected in action, replacing with zeros")
            action = torch.zeros_like(action)
        return action, action_log_prob, value

# ============= 无人机环境 =============
class DroneEnvironment:
    def __init__(self, phase):
        self.phase = phase
        self.reset()
    def reset(self):
        """重置环境"""
        self.drone_pos = np.array([SPACE_SIZE / 2, SPACE_SIZE / 2, SPACE_SIZE / 2])
        self.drone_vel = np.array([0.0, 0.0, 0.0])
        if self.phase == 1:
            self.target_pos = (0, 0, 0)  # 固定目标
        elif self.phase == 2:
            self.target_pos = self._random_position()  # 随机目标
        elif self.phase == 3:
            self.target_pos = self._random_position()  # 随机目标
            self.drone_pos = self._random_position()  # 随机起始位置
        self.targets_found = 0
        self.step_count = 0
        self.total_reward = 0
        return self._get_state()
    def _random_position(self):
        """生成随机位置"""
        return np.random.uniform(-SPACE_SIZE / 2, SPACE_SIZE / 2, 3)

    def _get_state(self):
        """获取状态（9维）"""
        return np.concatenate([self.drone_pos, self.target_pos])

    def step(self, action):
        """执行一步动作"""
        # 更新速度
        self.drone_vel = action
        # self.drone_vel = np.clip(self.drone_vel, -MAX_VELOCITY, MAX_VELOCITY)

        # 更新位置
        self.drone_pos += self.drone_vel * 0.1
        self.drone_pos = np.clip(self.drone_pos, -SPACE_SIZE / 2, SPACE_SIZE / 2)
        # 计算与目标的距离

        current_distance = np.linalg.norm(self.drone_pos - self.target_pos)
        previous_distance = self.previous_distance if hasattr(self, 'previous_distance') else current_distance
        distance_diff = current_distance - previous_distance

        # 初始化奖励
        reward = -0.1  # 时间惩罚
        reward -= current_distance * 0.01 # 距离惩罚
        done = False
        found_target = False
        if distance_diff > 0:  # 如果距离增大，给出惩罚
            reward -= distance_diff * 0.02
        elif distance_diff < 0:  # 如果距离减小，给出奖励
            reward += -distance_diff * 0.02
         # 边界惩罚
        if np.any(np.abs(self.drone_pos) > SPACE_SIZE / 2 * 0.8):  # 靠近边界
            reward -= 5
        # 方向奖励（鼓励朝目标方向移动）
        target_direction = self.target_pos - self.drone_pos
        target_direction = target_direction / np.linalg.norm(target_direction)
        velocity_direction = self.drone_vel / np.linalg.norm(self.drone_vel) if np.linalg.norm(
            self.drone_vel) > 0 else np.zeros(3)
        angle_reward = np.dot(target_direction, velocity_direction)
        reward += angle_reward * 10  # 方向奖励，越接近目标方向奖励越高
        # 检查是否找到目标
        if current_distance < COLLISION_THRESHOLD:
            reward += 50
            self.targets_found += 1
            found_target = True
            if self.targets_found >= TARGET_COUNT:
                # reward += 200  # 完成任务额外奖励
                done = True
            else:
                # self.target_pos = self._random_position()
                self.target_pos = np.array([0.0, 0.0, 0.0])
        elif COLLISION_THRESHOLD < current_distance < COLLISION_THRESHOLD * 2 :
            reward += 5 # 接近目标奖励

        elif COLLISION_THRESHOLD * 2 < current_distance < COLLISION_THRESHOLD * 3 :
            reward += 2  # 接近目标奖励

        elif COLLISION_THRESHOLD * 3 < current_distance < COLLISION_THRESHOLD * 4 :
            reward += 1 # 接近目标奖励

        self.previous_distance = current_distance
        self.step_count += 1
        self.total_reward += reward
        #reward -= np.linalg.norm(action) * 0.01  # 加速度的惩罚
        # 检查是否超时
        if self.step_count >= MAX_STEPS:
            done = True

        info = {
            'distance': current_distance,
            'targets_found': self.targets_found,
            'total_reward': self.total_reward
        }

        return self._get_state(), reward, done, info


# ============= PPO智能体 =============
class PPOAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = ActorCritic().to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def load_model(self, path="drone_ppo_model.pth"):
        """加载模型"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件不存在: {path}")

        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✅ 模型已加载: {path}")

        # 打印配置信息（可选）
        if 'config' in checkpoint:
            print("\n模型配置:")
            for key, value in checkpoint['config'].items():
                print(f"  {key}: {value}")

    def save_model(self, phase, path="drone_ppo_model.pth"):
        """保存当前阶段的模型"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'SPACE_SIZE': SPACE_SIZE,
                'MAX_VELOCITY': MAX_VELOCITY,
                'COLLISION_THRESHOLD': COLLISION_THRESHOLD,
                'TARGET_COUNT': TARGET_COUNT
            }
        }

        # 保存当前阶段模型
        phase_model_path = f"models/phase_{phase}_drone_ppo_model.pth"
        torch.save(checkpoint, phase_model_path)
        print(f"✅ 阶段{phase}模型已保存到: {phase_model_path}")
    def select_action(self, state):
        """选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action,log_prob, value = self.policy.get_action(state)

        return action.cpu().numpy()[0], log_prob.item(), value.item()

    def store_transition(self, state, action, log_prob, reward, value, done):
        """存储转换"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, next_value):
        """计算GAE优势函数"""
        advantages = []
        gae = 0

        values = self.values + [next_value]

        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + GAMMA * values[t + 1] * (1 - self.dones[t]) - values[t]
            gae = delta + GAMMA * LAMBDA * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = advantages + torch.FloatTensor(self.values).to(self.device)

        return advantages, returns

    def update(self):
        if len(self.states) < 2:
            print("Warning: Not enough data to update, skipping...")
            self.clear_buffer()
            return
        """更新策略"""
        last_state = torch.FloatTensor(self.states[-1]).unsqueeze(0).to(self.device)
        # 获取最后一个状态的价值

        _, last_value = self.policy(last_state)
        last_value = last_value.item() if not self.dones[-1] else 0

        # 计算优势和回报
        advantages, returns = self.compute_gae(last_value)

        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 转换为张量
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)

        # PPO更新
        for _ in range(EPOCHS):
            # 重新计算动作概率和价值
            action_means, values = self.policy(states)
            action_stds = torch.exp(self.policy.log_std)
            dist = Normal(action_means, action_stds)
            new_log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            # 计算比率
            ratio = torch.exp(new_log_probs - old_log_probs)

            # 计算替代损失
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - EPSILON, 1 + EPSILON) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # 价值损失
            values = values.squeeze(-1)
            critic_loss = nn.MSELoss()(values.squeeze(), returns)

            # 总损失
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            # 更新网络
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        # 清空缓冲区
        self.clear_buffer()

    def clear_buffer(self):
        """清空缓冲区"""
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

# ============= 可视化类 =============
class Visualizer:
    def __init__(self, env):
        self.env = env
        self.fig = plt.figure(figsize=(15, 6))

        # 3D可视化子图
        self.ax3d = self.fig.add_subplot(121, projection='3d')
        self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_xlabel('X')
        self.ax3d.set_ylabel('Y')
        self.ax3d.set_zlabel('Z')
        self.ax3d.set_title('3D环境可视化')

        # 奖励曲线子图
        self.ax_reward = self.fig.add_subplot(122)
        self.ax_reward.set_xlabel('Episode')
        self.ax_reward.set_ylabel('Total Reward')
        self.ax_reward.set_title('训练曲线')
        self.ax_reward.grid(True)

        self.episode_rewards = []
        self.episode_targets = []

    def update_3d(self):
        """更新3D可视化"""
        self.ax3d.clear()
        self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_xlabel('X')
        self.ax3d.set_ylabel('Y')
        self.ax3d.set_zlabel('Z')

        # 绘制无人机（红色）
        self.ax3d.scatter(*self.env.drone_pos, c='red', s=200, marker='o',
                          label='无人机', edgecolors='darkred', linewidths=2)

        # 绘制目标（蓝色）
        self.ax3d.scatter(*self.env.target_pos, c='blue', s=200, marker='*',
                          label='目标', edgecolors='darkblue', linewidths=2)

        # 绘制连线
        self.ax3d.plot([self.env.drone_pos[0], self.env.target_pos[0]],
                       [self.env.drone_pos[1], self.env.target_pos[1]],
                       [self.env.drone_pos[2], self.env.target_pos[2]],
                       'g--', alpha=0.3)

        # 显示信息
        distance = np.linalg.norm(self.env.drone_pos - self.env.target_pos)
        info_text = f'目标已找到: {self.env.targets_found}/{TARGET_COUNT}\n距离: {distance:.2f}\n'
        info_text += f'位置：({self.env.drone_pos[0]:.2f}, {self.env.drone_pos[1]:.2f}, {self.env.drone_pos[2]:.2f})\n'
        info_text += f'速度：({self.env.drone_vel[0]:.2f}, {self.env.drone_vel[1]:.2f}, {self.env.drone_vel[2]:.2f})'
        self.ax3d.text2D(0.05, 0.95, info_text, transform=self.ax3d.transAxes)

        self.ax3d.legend()

    def update_reward_plot(self):
        """更新奖励曲线"""
        if len(self.episode_rewards) > 0:
            self.ax_reward.clear()
            self.ax_reward.plot(self.episode_rewards, label='Episode Reward', alpha=0.6)

            # 计算移动平均
            if len(self.episode_rewards) > 10:
                window = 10
                moving_avg = np.convolve(self.episode_rewards,
                                         np.ones(window) / window, mode='valid')
                self.ax_reward.plot(range(window - 1, len(self.episode_rewards)),
                                    moving_avg, 'r-', label='Moving Average', linewidth=2)

            self.ax_reward.set_xlabel('Episode')
            self.ax_reward.set_ylabel('Total Reward')
            self.ax_reward.set_title('训练曲线')
            self.ax_reward.legend()
            self.ax_reward.grid(True)

    def add_episode_data(self, reward, targets):
        """添加回合数据"""
        self.episode_rewards.append(reward)
        self.episode_targets.append(targets)


# ============= 主训练函数 =============
def train():
    print("=" * 60)
    print("三维无人机PPO寻找目标训练系统")
    print("=" * 60)
    print(f"状态空间: 12维 [无人机位置(3) + 目标位置(3) + 无人机速度(3)]")
    print(f"动作空间: 3维 [加速度控制(ax, ay, az)]")
    print(f"训练回合数: {NUM_EPISODES}")
    print(f"设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    # 获取用户输入的阶段
    phase = int(input("选择训练阶段（1-固定目标，2-随机目标，3-随机目标+随机起始位置）: "))

    # 初始化环境和智能体
    env = DroneEnvironment(phase=phase)
    agent = PPOAgent()

    # 如果不是第1阶段，尝试加载前一阶段的模型
    if phase > 1:
        model_path = f"models/phase_{phase - 1}_drone_ppo_model.pth"
        try:
            agent.load_model(model_path)
        except FileNotFoundError:
            print(f"未找到第{phase - 1}阶段的模型，开始从头训练。")

    visualizer = Visualizer(env)

    plt.ion()

    best_reward = -float('inf')

    for episode in range(NUM_EPISODES):
        state = env.reset()
        episode_reward = 0
        steps = 0

        while True:
            action, log_prob, value = agent.select_action(state)

            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, log_prob, reward, value, done)

            episode_reward += reward
            state = next_state
            steps += 1

            # 更新可视化（每10步）
            if steps % 10 == 0:
                visualizer.update_3d()
                plt.pause(0.1)

            if done or len(agent.states) >= BATCH_SIZE:
                agent.update()

            if done:
                break

        # 记录数据
        visualizer.add_episode_data(episode_reward, env.targets_found)

        # 保存最佳模型
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save_model(phase, f"models/phase_{phase}_best_drone_ppo_model.pth")

        # 定期保存检查点
        # if (episode + 1) % 100 == 0:
        #     agent.save_model(phase, f"models/phase_{phase}_checkpoint_episode_{episode + 1}.pth")

        # 打印训练信息
        if episode % 10 == 0:
            avg_reward = np.mean(visualizer.episode_rewards[-10:]) if len(
                visualizer.episode_rewards) >= 10 else episode_reward
            avg_targets = np.mean(visualizer.episode_targets[-10:]) if len(
                visualizer.episode_targets) >= 10 else env.targets_found

            print(f"Episode {episode:4d} | "
                  f"Steps: {steps:3d} | "
                  f"Reward: {episode_reward:7.2f} | "
                  f"Avg Reward: {avg_reward:7.2f} | "
                  f"Targets: {env.targets_found:2d} | "
                  f"Avg Targets: {avg_targets:.2f} | "
                  f"Best: {best_reward:7.2f}")

            # 更新奖励曲线
            visualizer.update_reward_plot()
            plt.pause(0.001)

        # 任务完成
        if env.targets_found >= TARGET_COUNT:
            print(f"\n🎉 Episode {episode}: 成功完成任务！找到所有{TARGET_COUNT}个目标！")

    # 保存最终模型
    # agent.save_model(phase, f"models/phase_{phase}_final_drone_ppo_model.pth")

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳奖励: {best_reward:.2f}")
    print("=" * 60)

    # 保持窗口打开
    plt.ioff()
    plt.show(block=True)


if __name__ == "__main__":
    train()
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.distributions import Normal
# import matplotlib
#
# matplotlib.use('Qt5Agg')
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import os
# import json
#
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# from matplotlib import font_manager
#
# # 设置中文字体
# font_path = "C:\\Windows\\Fonts\\msyh.ttc"  # 适用于 Windows
# prop = font_manager.FontProperties(fname=font_path)
#
# # 更新 matplotlib 配置
# plt.rcParams['font.family'] = prop.get_name()
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
#
# # ============= 环境参数 =============
# SPACE_SIZE = 30  # 空间大小
# MAX_VELOCITY = 3.0  # 最大速度
# COLLISION_THRESHOLD = 3  # 碰撞阈值
# MAX_STEPS = 300  # 每回合最大步数
# TARGET_COUNT = 1  # 需要找到的目标数量
#
# # ============= PPO参数 =============
# GAMMA = 0.99  # 折扣因子
# LAMBDA = 0.95  # GAE参数
# EPSILON = 0.2  # PPO裁剪参数
# LEARNING_RATE = 3e-4
# BATCH_SIZE = 64
# EPOCHS = 10
# NUM_EPISODES = 300
#
#
# # ============= PPO神经网络 =============
# class ActorCritic(nn.Module):
#     def __init__(self, state_dim=6, action_dim=3, hidden_dim=64):
#         super(ActorCritic, self).__init__()
#
#         # Actor网络 - 添加LayerNorm防止梯度爆炸
#         self.actor = nn.Sequential(
#             nn.Linear(state_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, action_dim)
#         )
#
#         # Critic网络
#         self.critic = nn.Sequential(
#             nn.Linear(state_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#         # 动作标准差（可学习）- 初始化为较小的值
#         self.log_std = nn.Parameter(torch.ones(action_dim) * -1.0)
#
#         # 初始化权重
#         self._initialize_weights()
#
#     def _initialize_weights(self):
#         """使用正交初始化"""
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
#                 nn.init.constant_(m.bias, 0)
#
#     def forward(self, state):
#         # 检查输入是否有NaN
#         if torch.isnan(state).any():
#             print("Warning: NaN in input state")
#             state = torch.nan_to_num(state, nan=0.0)
#
#         action_mean = self.actor(state)
#         value = self.critic(state)
#
#         # 检查输出是否有NaN
#         if torch.isnan(action_mean).any():
#             print("Warning: NaN in action_mean, resetting network might be needed")
#             action_mean = torch.zeros_like(action_mean)
#         if torch.isnan(value).any():
#             print("Warning: NaN in value")
#             value = torch.zeros_like(value)
#
#         return action_mean, value
#
#     def get_action(self, state):
#         # 获取动作均值和价值
#         action_mean, value = self.forward(state)
#
#         # 获取标准差，并限制其最小值和最大值
#         action_std = torch.exp(self.log_std).clamp(min=0.1, max=2.0)
#
#         # 使用Normal分布生成动作
#         dist = Normal(action_mean, action_std)
#         action = dist.sample()
#
#         action_log_prob = dist.log_prob(action).sum(dim=-1)
#
#         # 限制动作范围
#         action = torch.clamp(action, -MAX_VELOCITY, MAX_VELOCITY)
#
#         # 检查NaN
#         if torch.isnan(action).any() or torch.isnan(action_log_prob).any():
#             print("Warning: NaN detected in action/log_prob, replacing with zeros")
#             action = torch.zeros_like(action)
#             action_log_prob = torch.zeros_like(action_log_prob)
#
#         return action, action_log_prob, value
#
#
# # ============= 无人机环境 =============
# class DroneEnvironment:
#     def __init__(self, phase):
#         self.phase = phase
#         self.previous_distance = None
#         self.reset()
#
#     def reset(self):
#         """重置环境"""
#         self.drone_pos = np.array([SPACE_SIZE / 2, SPACE_SIZE / 2, SPACE_SIZE / 2])
#         self.drone_vel = np.array([0.0, 0.0, 0.0])
#         if self.phase == 1:
#             self.target_pos = np.array([0.0, 0.0, 0.0])  # 固定目标
#         elif self.phase == 2:
#             self.target_pos = self._random_position()  # 随机目标
#         elif self.phase == 3:
#             self.target_pos = self._random_position()  # 随机目标
#             self.drone_pos = self._random_position()  # 随机起始位置
#         self.targets_found = 0
#         self.step_count = 0
#         self.total_reward = 0
#         self.previous_distance = np.linalg.norm(self.drone_pos - self.target_pos)
#         return self._get_state()
#
#     def _random_position(self):
#         """生成随机位置"""
#         return np.random.uniform(-SPACE_SIZE / 2, SPACE_SIZE / 2, 3)
#
#     def _get_state(self):
#         """获取状态（6维）"""
#         return np.concatenate([self.drone_pos, self.target_pos])
#
#     def step(self, action):
#         """执行一步动作"""
#         # 更新速度
#         self.drone_vel = action
#
#         # 更新位置
#         self.drone_pos += self.drone_vel * 0.1
#         self.drone_pos = np.clip(self.drone_pos, -SPACE_SIZE / 2, SPACE_SIZE / 2)
#
#         # 计算与目标的距离
#         current_distance = np.linalg.norm(self.drone_pos - self.target_pos)
#         distance_diff = current_distance - self.previous_distance
#
#         # 初始化奖励
#         reward = -0.1  # 时间惩罚
#         reward -= current_distance * 0.01  # 距离惩罚
#         done = False
#         found_target = False
#
#         if distance_diff > 0:  # 如果距离增大，给出惩罚
#             reward -= distance_diff * 0.02
#         elif distance_diff < 0:  # 如果距离减小，给出奖励
#             reward += -distance_diff * 0.02
#
#         # 边界惩罚
#         if np.any(np.abs(self.drone_pos) > SPACE_SIZE / 2 * 0.8):
#             reward -= 5
#
#         # 方向奖励
#         target_direction = self.target_pos - self.drone_pos
#         if np.linalg.norm(target_direction) > 1e-6:
#             target_direction = target_direction / np.linalg.norm(target_direction)
#             if np.linalg.norm(self.drone_vel) > 1e-6:
#                 velocity_direction = self.drone_vel / np.linalg.norm(self.drone_vel)
#                 angle_reward = np.dot(target_direction, velocity_direction)
#                 reward += angle_reward * 10
#
#         # 检查是否找到目标
#         if current_distance < COLLISION_THRESHOLD:
#             reward += 50
#             self.targets_found += 1
#             found_target = True
#             if self.targets_found >= TARGET_COUNT:
#                 done = True
#             else:
#                 self.target_pos = np.array([0.0, 0.0, 0.0])
#         elif COLLISION_THRESHOLD < current_distance < COLLISION_THRESHOLD * 2:
#             reward += 5
#         elif COLLISION_THRESHOLD * 2 < current_distance < COLLISION_THRESHOLD * 3:
#             reward += 2
#         elif COLLISION_THRESHOLD * 3 < current_distance < COLLISION_THRESHOLD * 4:
#             reward += 1
#
#         self.previous_distance = current_distance
#         self.step_count += 1
#         self.total_reward += reward
#
#         # 检查是否超时
#         if self.step_count >= MAX_STEPS:
#             done = True
#
#         info = {
#             'distance': current_distance,
#             'targets_found': self.targets_found,
#             'total_reward': self.total_reward
#         }
#
#         return self._get_state(), reward, done, info
#
#
# # ============= PPO智能体 =============
# class PPOAgent:
#     def __init__(self):
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.policy = ActorCritic().to(self.device)
#         self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
#
#         self.states = []
#         self.actions = []
#         self.log_probs = []
#         self.rewards = []
#         self.values = []
#         self.dones = []
#
#     def load_model(self, path="drone_ppo_model.pth"):
#         """加载模型"""
#         if not os.path.exists(path):
#             raise FileNotFoundError(f"模型文件不存在: {path}")
#
#         checkpoint = torch.load(path, map_location=self.device)
#         self.policy.load_state_dict(checkpoint['policy_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         print(f"✅ 模型已加载: {path}")
#
#         if 'config' in checkpoint:
#             print("\n模型配置:")
#             for key, value in checkpoint['config'].items():
#                 print(f"  {key}: {value}")
#
#     def save_model(self, phase, path="drone_ppo_model.pth"):
#         """保存当前阶段的模型"""
#         os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
#
#         checkpoint = {
#             'policy_state_dict': self.policy.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'config': {
#                 'SPACE_SIZE': SPACE_SIZE,
#                 'MAX_VELOCITY': MAX_VELOCITY,
#                 'COLLISION_THRESHOLD': COLLISION_THRESHOLD,
#                 'TARGET_COUNT': TARGET_COUNT
#             }
#         }
#
#         phase_model_path = f"models/phase_{phase}_drone_ppo_model.pth"
#         torch.save(checkpoint, phase_model_path)
#         print(f"✅ 阶段{phase}模型已保存到: {phase_model_path}")
#
#     def select_action(self, state):
#         """选择动作"""
#         state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
#         with torch.no_grad():
#             action, log_prob, value = self.policy.get_action(state)
#
#         return action.cpu().numpy()[0], log_prob.item(), value.item()
#
#     def store_transition(self, state, action, log_prob, reward, value, done):
#         """存储转换"""
#         self.states.append(state)
#         self.actions.append(action)
#         self.log_probs.append(log_prob)
#         self.rewards.append(reward)
#         self.values.append(value)
#         self.dones.append(done)
#
#     def compute_gae(self, next_value):
#         """计算GAE优势函数"""
#         advantages = []
#         gae = 0
#
#         values = self.values + [next_value]
#
#         for t in reversed(range(len(self.rewards))):
#             delta = self.rewards[t] + GAMMA * values[t + 1] * (1 - self.dones[t]) - values[t]
#             gae = delta + GAMMA * LAMBDA * (1 - self.dones[t]) * gae
#             advantages.insert(0, gae)
#
#         advantages = torch.FloatTensor(advantages).to(self.device)
#         returns = advantages + torch.FloatTensor(self.values).to(self.device)
#
#         return advantages, returns
#
#     def update(self):
#         """更新策略"""
#         # 检查是否有足够的数据
#         if len(self.states) < 2:
#             print("Warning: Not enough data to update, skipping...")
#             self.clear_buffer()
#             return
#
#         last_state = torch.FloatTensor(self.states[-1]).unsqueeze(0).to(self.device)
#         _, last_value = self.policy(last_state)
#         last_value = last_value.item() if not self.dones[-1] else 0
#
#         # 计算优势和回报
#         advantages, returns = self.compute_gae(last_value)
#
#         # 标准化优势 - 修复std计算
#         if len(advantages) > 1:
#             advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
#         else:
#             advantages = advantages - advantages.mean()
#
#         # 转换为张量
#         states = torch.FloatTensor(np.array(self.states)).to(self.device)
#         actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
#         old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
#
#         # PPO更新
#         for epoch in range(EPOCHS):
#             # 重新计算动作概率和价值
#             action_means, values = self.policy(states)
#
#             # 检查NaN
#             if torch.isnan(action_means).any() or torch.isnan(values).any():
#                 print(f"Warning: NaN detected in epoch {epoch}, skipping this update")
#                 break
#
#             action_stds = torch.exp(self.policy.log_std).clamp(min=0.1, max=2.0)
#             dist = Normal(action_means, action_stds)
#             new_log_probs = dist.log_prob(actions).sum(dim=-1)
#             entropy = dist.entropy().sum(dim=-1).mean()
#
#             # 计算比率
#             ratio = torch.exp(new_log_probs - old_log_probs)
#
#             # 计算替代损失
#             surr1 = ratio * advantages
#             surr2 = torch.clamp(ratio, 1 - EPSILON, 1 + EPSILON) * advantages
#             actor_loss = -torch.min(surr1, surr2).mean()
#
#             # 价值损失 - 修复形状不匹配问题
#             values = values.squeeze(-1)  # 确保形状匹配
#             critic_loss = nn.MSELoss()(values, returns)
#
#             # 总损失
#             loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
#
#             # 检查损失是否为NaN
#             if torch.isnan(loss):
#                 print(f"Warning: NaN loss detected in epoch {epoch}, skipping")
#                 break
#
#             # 更新网络
#             self.optimizer.zero_grad()
#             loss.backward()
#             nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
#             self.optimizer.step()
#
#         # 清空缓冲区
#         self.clear_buffer()
#
#     def clear_buffer(self):
#         """清空缓冲区"""
#         self.states = []
#         self.actions = []
#         self.log_probs = []
#         self.rewards = []
#         self.values = []
#         self.dones = []
#
#
# # ============= 可视化类 =============
# class Visualizer:
#     def __init__(self, env):
#         self.env = env
#         self.fig = plt.figure(figsize=(15, 6))
#
#         # 3D可视化子图
#         self.ax3d = self.fig.add_subplot(121, projection='3d')
#         self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_xlabel('X')
#         self.ax3d.set_ylabel('Y')
#         self.ax3d.set_zlabel('Z')
#         self.ax3d.set_title('3D环境可视化')
#
#         # 奖励曲线子图
#         self.ax_reward = self.fig.add_subplot(122)
#         self.ax_reward.set_xlabel('Episode')
#         self.ax_reward.set_ylabel('Total Reward')
#         self.ax_reward.set_title('训练曲线')
#         self.ax_reward.grid(True)
#
#         self.episode_rewards = []
#         self.episode_targets = []
#
#     def update_3d(self):
#         """更新3D可视化"""
#         self.ax3d.clear()
#         self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
#         self.ax3d.set_xlabel('X')
#         self.ax3d.set_ylabel('Y')
#         self.ax3d.set_zlabel('Z')
#
#         # 绘制无人机（红色）
#         self.ax3d.scatter(*self.env.drone_pos, c='red', s=200, marker='o',
#                           label='无人机', edgecolors='darkred', linewidths=2)
#
#         # 绘制目标（蓝色）
#         self.ax3d.scatter(*self.env.target_pos, c='blue', s=200, marker='*',
#                           label='目标', edgecolors='darkblue', linewidths=2)
#
#         # 绘制连线
#         self.ax3d.plot([self.env.drone_pos[0], self.env.target_pos[0]],
#                        [self.env.drone_pos[1], self.env.target_pos[1]],
#                        [self.env.drone_pos[2], self.env.target_pos[2]],
#                        'g--', alpha=0.3)
#
#         # 显示信息
#         distance = np.linalg.norm(self.env.drone_pos - self.env.target_pos)
#         info_text = f'目标已找到: {self.env.targets_found}/{TARGET_COUNT}\n距离: {distance:.2f}\n'
#         info_text += f'位置：({self.env.drone_pos[0]:.2f}, {self.env.drone_pos[1]:.2f}, {self.env.drone_pos[2]:.2f})\n'
#         info_text += f'速度：({self.env.drone_vel[0]:.2f}, {self.env.drone_vel[1]:.2f}, {self.env.drone_vel[2]:.2f})'
#         self.ax3d.text2D(0.05, 0.95, info_text, transform=self.ax3d.transAxes)
#
#         self.ax3d.legend()
#
#     def update_reward_plot(self):
#         """更新奖励曲线"""
#         if len(self.episode_rewards) > 0:
#             self.ax_reward.clear()
#             self.ax_reward.plot(self.episode_rewards, label='Episode Reward', alpha=0.6)
#
#             # 计算移动平均
#             if len(self.episode_rewards) > 10:
#                 window = 10
#                 moving_avg = np.convolve(self.episode_rewards,
#                                          np.ones(window) / window, mode='valid')
#                 self.ax_reward.plot(range(window - 1, len(self.episode_rewards)),
#                                     moving_avg, 'r-', label='Moving Average', linewidth=2)
#
#             self.ax_reward.set_xlabel('Episode')
#             self.ax_reward.set_ylabel('Total Reward')
#             self.ax_reward.set_title('训练曲线')
#             self.ax_reward.legend()
#             self.ax_reward.grid(True)
#
#     def add_episode_data(self, reward, targets):
#         """添加回合数据"""
#         self.episode_rewards.append(reward)
#         self.episode_targets.append(targets)
#
#
# # ============= 主训练函数 =============
# def train():
#     print("=" * 60)
#     print("三维无人机PPO寻找目标训练系统")
#     print("=" * 60)
#     print(f"状态空间: 6维 [无人机位置(3) + 目标位置(3)]")
#     print(f"动作空间: 3维 [速度控制(vx, vy, vz)]")
#     print(f"训练回合数: {NUM_EPISODES}")
#     print(f"设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
#     print("=" * 60)
#
#     # 获取用户输入的阶段
#     phase = int(input("选择训练阶段（1-固定目标，2-随机目标，3-随机目标+随机起始位置）: "))
#
#     # 初始化环境和智能体
#     env = DroneEnvironment(phase=phase)
#     agent = PPOAgent()
#
#     # 如果不是第1阶段，尝试加载前一阶段的模型
#     if phase > 1:
#         model_path = f"models/phase_{phase - 1}_drone_ppo_model.pth"
#         try:
#             agent.load_model(model_path)
#         except FileNotFoundError:
#             print(f"未找到第{phase - 1}阶段的模型，开始从头训练。")
#
#     visualizer = Visualizer(env)
#     plt.ion()
#
#     best_reward = -float('inf')
#
#     for episode in range(NUM_EPISODES):
#         state = env.reset()
#         episode_reward = 0
#         steps = 0
#
#         while True:
#             action, log_prob, value = agent.select_action(state)
#
#             next_state, reward, done, info = env.step(action)
#
#             agent.store_transition(state, action, log_prob, reward, value, done)
#
#             episode_reward += reward
#             state = next_state
#             steps += 1
#
#             # 更新可视化（每10步）
#             if steps % 10 == 0:
#                 visualizer.update_3d()
#                 plt.pause(0.01)
#
#             if done or len(agent.states) >= BATCH_SIZE:
#                 agent.update()
#
#             if done:
#                 break
#
#         # 记录数据
#         visualizer.add_episode_data(episode_reward, env.targets_found)
#
#         # 保存最佳模型
#         if episode_reward > best_reward:
#             best_reward = episode_reward
#             agent.save_model(phase, f"models/phase_{phase}_best_drone_ppo_model.pth")
#
#         # 打印训练信息
#         if episode % 10 == 0:
#             avg_reward = np.mean(visualizer.episode_rewards[-10:]) if len(
#                 visualizer.episode_rewards) >= 10 else episode_reward
#             avg_targets = np.mean(visualizer.episode_targets[-10:]) if len(
#                 visualizer.episode_targets) >= 10 else env.targets_found
#
#             print(f"Episode {episode:4d} | "
#                   f"Steps: {steps:3d} | "
#                   f"Reward: {episode_reward:7.2f} | "
#                   f"Avg Reward: {avg_reward:7.2f} | "
#                   f"Targets: {env.targets_found:2d} | "
#                   f"Avg Targets: {avg_targets:.2f} | "
#                   f"Best: {best_reward:7.2f}")
#
#             # 更新奖励曲线
#             visualizer.update_reward_plot()
#             plt.pause(0.001)
#
#         # 任务完成
#         if env.targets_found >= TARGET_COUNT:
#             print(f"\n🎉 Episode {episode}: 成功完成任务！找到所有{TARGET_COUNT}个目标！")
#
#     # 保存最终模型
#     agent.save_model(phase, f"models/phase_{phase}_final_drone_ppo_model.pth")
#
#     print("\n" + "=" * 60)
#     print("训练完成！")
#     print(f"最佳奖励: {best_reward:.2f}")
#     print("=" * 60)
#
#     # 保持窗口打开
#     plt.ioff()
#     plt.show(block=True)
#
#
# if __name__ == "__main__":
#     train()