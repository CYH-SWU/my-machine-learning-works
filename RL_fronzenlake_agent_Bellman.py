import collections
import gymnasium as gym
from tensorboardX import SummaryWriter

ENV_NAME = 'FrozenLake8x8-v1'
GAMMA = 0.9
TEST_EPISODES = 20
RANDOM_STEPS = 100

'''使用表格学习与贝尔曼方程训练frozenlake(8 * 8, 光滑版)智能体'''


class Agent():
    def __init__(self):
        self.env = gym.make(ENV_NAME)
        self.state, info = self.env.reset()
        self.rewards = collections.defaultdict(float)# 存储每步奖励
        self.transits = collections.defaultdict(
            collections.Counter)# 存储转移次数
        self.values = collections.defaultdict(float)# 存储Q值

    def select_action(self, state):
        best_action, best_value = None, None
        for action in range(self.env.action_space.n):
            action_value = self.values[(state, action)]
            if best_action is None or best_value < action_value:
                best_action = action
                best_value = action_value
        return best_action

    def value_interation(self):
        for state in range(self.env.observation_space.n):
            for action in range(self.env.action_space.n):
                action_value = 0.0
                target_counts = self.transits[(state, action)]
                total = sum(target_counts.values())
                for tgt_state, count in target_counts.items():
                    reward = self.rewards[(state, action, tgt_state)]
                    best_action = self.select_action(tgt_state)
                    val = reward + GAMMA * self.values[(tgt_state, best_action)]
                    action_value += (count / total) * val
                self.values[(state, action)] = action_value

    def play_n_random_steps(self, counts):
        for _ in range(counts):
            action = self.env.action_space.sample()
            new_state, reward, done, truncated, info = self.env.step(action)
            # 存储当前的步骤奖励与转移次数
            self.rewards[(self.state, action, new_state)] = reward
            self.transits[(self.state, action)][new_state] += 1
            if done or truncated:
                self.state, info = self.env.reset()
            else:
                self.state = new_state
    
    def play_episode(self, env):
        state, info = env.reset()
        total_reward = 0.0
        while True:
            action = self.select_action(state)
            new_state, reward, done, truncated, info = env.step(action)
            # 更新当前的步骤奖励与转移次数
            self.rewards[(state, action, new_state)] = reward
            self.transits[(state, action)][new_state] += 1
            total_reward += reward
            if done or truncated:
                break
            state = new_state
        return total_reward
    

if __name__ == '__main__':
    test_env = gym.make(ENV_NAME, render_mode="rgb_array")
    test_env = gym.wrappers.RecordVideo(test_env, './videos/RL_frozenlake_agent_Bellman')
    agent = Agent()
    writer = SummaryWriter(comment="-v-iteration")
    iter_no = 0
    best_reward = 0.0

    while True:
        iter_no += 1
        agent.play_n_random_steps(RANDOM_STEPS)
        agent.value_interation()

        reward = 0.0
        for _ in range(TEST_EPISODES):
            reward += agent.play_episode(test_env)
        reward /= TEST_EPISODES
        writer.add_scalar("reward", reward, iter_no)
        if reward > best_reward:
            print("Best reward updated %.3f -> %.3f" % (
                best_reward, reward))
            best_reward = reward
        if reward > 0.80:
            print("Solved in %d iterations!" % iter_no)
            break
    writer.close()
    agent.env.close()
    test_env.close()

