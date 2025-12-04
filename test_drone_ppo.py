import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import os
from matplotlib import font_manager

# 设置中文字体
font_path = "C:\\Windows\\Fonts\\msyh.ttc"  # 适用于 Windows
prop = font_manager.FontProperties(fname=font_path)

# 更新 matplotlib 配置
plt.rcParams['font.family'] = prop.get_name()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ============= 环境参数 =============
SPACE_SIZE = 30
MAX_VELOCITY = 3.0
MAX_ACCELERATION = 1.5
COLLISION_THRESHOLD = 3.0
MAX_STEPS =1000
TARGET_COUNT = 1


# ============= PPO神经网络（与训练程序相同）=============
class ActorCritic(nn.Module):
    def __init__(self, state_dim=6, action_dim=3, hidden_dim=64):
        super(ActorCritic, self).__init__()

        # Actor网络
        self.actor = nn.Sequential(
            # nn.Linear(state_dim, hidden_dim),
            # nn.LayerNorm(hidden_dim),
            # nn.Tanh(),
            # nn.Linear(hidden_dim, hidden_dim),
            # nn.LayerNorm(hidden_dim),
            # nn.Tanh(),
            # nn.Linear(hidden_dim, action_dim)
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        # Critic网络
        self.critic = nn.Sequential(
            # nn.Linear(state_dim, hidden_dim),
            # nn.LayerNorm(hidden_dim),
            # nn.Tanh(),
            # nn.Linear(hidden_dim, hidden_dim),
            # nn.LayerNorm(hidden_dim),
            # nn.Tanh(),
            # nn.Linear(hidden_dim, 1)
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # 动作标准差
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        action_mean = self.actor(state)
        value = self.critic(state)
        return action_mean, value

    def get_deterministic_action(self, state):
        """获取确定性动作（用于测试）"""
        action_mean, _ = self.forward(state)
        action = torch.clamp(action_mean, -MAX_VELOCITY, MAX_VELOCITY)
        return action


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
            self.target_pos = np.array([0, 0, 0])  # 固定目标
        elif self.phase == 2:
            self.target_pos = self._random_position()  # 随机目标
        elif self.phase == 3:
            self.target_pos = self._random_position()  # 随机目标
            self.drone_pos = self._random_position()  # 随机起始位置
        self.targets_found = 0
        self.step_count = 0
        self.total_reward = 0


        # 记录轨迹
        self.trajectory = {'drone': [self.drone_pos.copy()],
                           'target': [self.target_pos.copy()]}

        return self._get_state()

    def _random_position(self):
        """生成随机位置"""
        return np.random.uniform(-SPACE_SIZE / 2, SPACE_SIZE / 2, 3)

    def _get_state(self):
        """获取状态（12维）"""
        return np.concatenate([self.drone_pos, self.target_pos])

    def step(self, action):
        """执行一步动作"""
        self.drone_vel = action
        self.drone_vel = np.clip(self.drone_vel, -MAX_VELOCITY, MAX_VELOCITY)

        # 更新位置
        self.drone_pos += self.drone_vel * 0.1
        self.drone_pos = np.clip(self.drone_pos, -SPACE_SIZE / 2, SPACE_SIZE / 2)

        # 记录轨迹
        self.trajectory['drone'].append(self.drone_pos.copy())

        # 计算与目标的距离
        # distance = np.linalg.norm(self.drone_pos - self.target_pos)
        current_distance = np.linalg.norm(self.drone_pos - self.target_pos)
        previous_distance = self.previous_distance if hasattr(self, 'previous_distance') else current_distance
        distance_diff = current_distance - previous_distance

        # 初始化奖励
        reward = -0.1  # 时间惩罚
        reward -= current_distance * 0.01  # 距离惩罚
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
            reward += 5  # 接近目标奖励

        elif COLLISION_THRESHOLD * 2 < current_distance < COLLISION_THRESHOLD * 3 :
            reward += 2  # 接近目标奖励

        elif COLLISION_THRESHOLD * 3 < current_distance < COLLISION_THRESHOLD * 4 :
            reward += 1  # 接近目标奖励


        self.previous_distance = current_distance
        self.step_count += 1
        self.total_reward += reward
        # reward -= np.linalg.norm(action) * 0.01  # 加速度的惩罚
        # 检查是否超时
        if self.step_count >= MAX_STEPS:
            done = True

        info = {
            'distance': current_distance,
            'targets_found': self.targets_found,
            'total_reward': self.total_reward,
            'found_target': found_target
        }

        return self._get_state(), reward, done, info


# ============= 测试智能体 =============
class TestAgent:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = ActorCritic().to(self.device)
        self.load_model(model_path)
        self.policy.eval()  # 设置为评估模式

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        print(f"✅ 模型已加载: {path}")

        if 'config' in checkpoint:
            print("\n模型配置:")
            for key, value in checkpoint['config'].items():
                print(f"  {key}: {value}")
        print()

    def select_action(self, state, deterministic=True):
        """选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if deterministic:
                action = self.policy.get_deterministic_action(state)
            else:
                action, _, _ = self.policy.get_action(state)

        return action.cpu().numpy()[0]


# ============= 可视化类 =============
class TestVisualizer:
    def __init__(self):
        self.fig = plt.figure(figsize=(16, 8))

        # 3D可视化子图
        self.ax3d = self.fig.add_subplot(121, projection='3d')
        self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_xlabel('X')
        self.ax3d.set_ylabel('Y')
        self.ax3d.set_zlabel('Z')
        self.ax3d.set_title('3D环境可视化 - 测试模式', fontsize=14, fontweight='bold')

        # 统计信息子图
        self.ax_info = self.fig.add_subplot(122)
        self.ax_info.axis('off')

        plt.tight_layout()

    def update(self, env, step, episode_num):
        """更新可视化"""
        self.ax3d.clear()
        self.ax3d.set_xlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_ylim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_zlim(-SPACE_SIZE / 2, SPACE_SIZE / 2)
        self.ax3d.set_xlabel('X')
        self.ax3d.set_ylabel('Y')
        self.ax3d.set_zlabel('Z')


        # 绘制轨迹
        if len(env.trajectory['drone']) > 1:
            trajectory = np.array(env.trajectory['drone'])
            self.ax3d.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
                           'r-', alpha=0.3, linewidth=1, label='无人机轨迹')

        # 绘制无人机（红色）
        self.ax3d.scatter(*env.drone_pos, c='red', s=300, marker='o',
                          label='无人机', edgecolors='darkred', linewidths=3)

        # 绘制目标（蓝色）
        self.ax3d.scatter(*env.target_pos, c='blue', s=300, marker='*',
                          label='目标', edgecolors='darkblue', linewidths=3)

        # 绘制连线
        self.ax3d.plot([env.drone_pos[0], env.target_pos[0]],
                       [env.drone_pos[1], env.target_pos[1]],
                       [env.drone_pos[2], env.target_pos[2]],
                       'g--', alpha=0.5, linewidth=2)

        # 显示距离
        distance = np.linalg.norm(env.drone_pos - env.target_pos)
        info_text = f'距离: {distance:.2f}m'
        self.ax3d.text2D(0.05, 0.95, info_text, transform=self.ax3d.transAxes,
                         fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        self.ax3d.legend(loc='upper right')

        # 更新统计信息
        self.ax_info.clear()
        self.ax_info.axis('off')

        info_text = f"""
        ═══════════════════════════════════════
                     测 试 统 计 信 息
        ═══════════════════════════════════════

        📊 回合信息
        ───────────────────────────────────────
        当前回合:          {episode_num}
        当前步数:          {step}
        总步数上限:        {MAX_STEPS}

        🎯 任务进度
        ───────────────────────────────────────
        已找到目标:        {env.targets_found}/{TARGET_COUNT}
        任务完成度:        {env.targets_found / TARGET_COUNT * 100:.1f}%

        📍 位置信息
        ───────────────────────────────────────
        无人机位置:        ({env.drone_pos[0]:.1f}, {env.drone_pos[1]:.1f}, {env.drone_pos[2]:.1f})
        目标位置:          ({env.target_pos[0]:.1f}, {env.target_pos[1]:.1f}, {env.target_pos[2]:.1f})
        当前距离:          {distance:.2f}m

        🚀 运动状态
        ───────────────────────────────────────
        速度:              ({env.drone_vel[0]:.2f}, {env.drone_vel[1]:.2f}, {env.drone_vel[2]:.2f})
        速度大小:          {np.linalg.norm(env.drone_vel):.2f}m/s

        🏆 奖励信息
        ───────────────────────────────────────
        累计奖励:          {env.total_reward:.2f}
        平均奖励:          {env.total_reward / step if step > 0 else 0:.2f}

        ═══════════════════════════════════════
        """

        self.ax_info.text(0.1, 0.5, info_text, fontsize=11, fontproperties=prop,
                          verticalalignment='center')


# ============= 测试函数 =============
def test_model(model_path="models/final_drone_ppo_model.pth", num_episodes=5,
               render=True, deterministic=True):
    """
    测试训练好的模型

    参数:
        model_path: 模型路径
        num_episodes: 测试回合数
        render: 是否可视化
        deterministic: 是否使用确定性策略
    """
    print("=" * 60)
    print("三维无人机PPO模型测试程序")
    print("=" * 60)

    # 加载模型
    agent = TestAgent(model_path)
    env = DroneEnvironment()

    if render:
        visualizer = TestVisualizer()
        plt.ion()

    # 统计信息
    all_rewards = []
    all_targets = []
    all_steps = []
    success_count = 0

    for episode in range(num_episodes):
        print(f"\n{'=' * 60}")
        print(f"开始测试回合 {episode + 1}/{num_episodes}")
        print(f"{'=' * 60}")

        state = env.reset()
        episode_reward = 0
        steps = 0

        while True:
            # 选择动作
            action = agent.select_action(state, deterministic=deterministic)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            episode_reward += reward
            state = next_state
            steps += 1

            # 打印关键信息
            if info['found_target']:
                print(f"  ✅ 步数 {steps}: 找到目标！已找到 {info['targets_found']}/{TARGET_COUNT}")

            # 可视化
            if render and steps % 5 == 0:
                visualizer.update(env, steps, episode + 1)
                plt.pause(0.01)

            if done:
                break

        # 记录统计信息
        all_rewards.append(episode_reward)
        all_targets.append(env.targets_found)
        all_steps.append(steps)

        if env.targets_found >= TARGET_COUNT:
            success_count += 1
            print(f"\n  🎉 成功完成任务！")
        else:
            print(f"\n  ⚠️  未完成任务，仅找到 {env.targets_found}/{TARGET_COUNT} 个目标")

        print(f"\n回合总结:")
        print(f"  - 总步数: {steps}")
        print(f"  - 总奖励: {episode_reward:.2f}")
        print(f"  - 找到目标: {env.targets_found}/{TARGET_COUNT}")

        # 最后一帧停留时间
        if render:
            visualizer.update(env, steps, episode + 1)
            plt.pause(2)

    # 打印总体统计
    print(f"\n{'=' * 60}")
    print("测试完成 - 总体统计")
    print(f"{'=' * 60}")
    print(f"测试回合数:        {num_episodes}")
    print(f"成功回合数:        {success_count}")
    print(f"成功率:            {success_count / num_episodes * 100:.1f}%")
    print(f"平均奖励:          {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"平均步数:          {np.mean(all_steps):.1f} ± {np.std(all_steps):.1f}")
    print(f"平均找到目标数:    {np.mean(all_targets):.1f} ± {np.std(all_targets):.1f}")
    print(f"{'=' * 60}")

    if render:
        plt.ioff()
        plt.show()


# ============= 交互式测试函数 =============
def interactive_test(model_path="models/final_drone_ppo_model.pth"):
    """交互式测试模式"""
    print("=" * 60)
    print("交互式测试模式")
    print("=" * 60)
    print("按 Enter 键开始新回合，输入 'q' 退出")
    phase = int(input("选择训练阶段（1-固定目标，2-随机目标，3-随机目标+随机起始位置）: "))
    if phase == 1:
        model_path = "models/phase_1_drone_ppo_model.pth"
    elif phase == 2:
        model_path = "models/phase_2_drone_ppo_model.pth"
    elif phase == 3:
        model_path = "models/phase_3_drone_ppo_model.pth"

    agent = TestAgent(model_path)
    env = DroneEnvironment(phase)
    visualizer = TestVisualizer()
    plt.ion()

    episode = 0

    while True:
        user_input = input(f"\n按 Enter 开始第 {episode + 1} 回合 (或输入 'q' 退出): ")
        if user_input.lower() == 'q':
            break

        state = env.reset()
        steps = 0

        print(f"\n开始回合 {episode + 1}...")

        while True:
            action = agent.select_action(state, deterministic=True)
            next_state, reward, done, info = env.step(action)

            state = next_state
            steps += 1

            if info['found_target']:
                print(f"  步数 {steps}: 找到目标！({info['targets_found']}/{TARGET_COUNT})")

            visualizer.update(env, steps, episode + 1)
            plt.pause(0.01)

            if done:
                print(f"\n回合结束！")
                print(f"  总步数: {steps}")
                print(f"  总奖励: {env.total_reward:.2f}")
                print(f"  找到目标: {env.targets_found}/{TARGET_COUNT}")
                break

        episode += 1

    plt.ioff()
    plt.close()
    print("\n测试结束！")


if __name__ == "__main__":
    import sys

    # 检查命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "interactive":
            interactive_test()
        else:
            model_path = sys.argv[1]
            num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
            test_model(model_path, num_episodes)
    else:
        # 默认测试最佳模型
        test_model("models/final_drone_ppo_model.pth", num_episodes=5)