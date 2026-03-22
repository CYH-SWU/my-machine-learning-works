import collections
from tensorboardX import SummaryWriter
import gymnasium as gym

ENV_NAME = 'FrozenLake8x8-v1'
GAMMA = 0.9
TEST_EPISODES = 20
ALPHA = 0.2
SAMPLE_SIZE = 100

'''使用了改进的Q-learning训练了frozenlake8x8-v1的模型'''

class Agent():
    def __init__(self):
        self.env = gym.make(ENV_NAME)
        self.state, _  = self.env.reset()
        self.values = collections.defaultdict(float)

    
    def sample_env(self):
        action = self.env.action_space.sample()
        old_state = self.state
        new_state, reward, done, truncated, _ = self.env.step(action)
        if done or truncated:
            self.state, _ = self.env.reset()
        else:
            self.state = new_state
        return old_state, action, reward, new_state
    
    def best_value_and_action(self, state):
        best_action, best_value = None, None
        for action in range(self.env.action_space.n):
            val = self.values[(state, action)]
            if best_action is None or best_value < val:
                best_action = action
                best_value = val
        return best_value, best_action
    
    def value_update(self, s, a, r, next_s):
        best_v, _ = self.best_value_and_action(next_s)
        new_v = r + GAMMA * best_v
        old_v = self.values[(s, a)]
        self.values[(s, a)] = (1 - ALPHA) * old_v + ALPHA * new_v

    def play_episode(self, env):
        state, _ = env.reset()
        total_reward = 0.0
        while True:
            _, action = self.best_value_and_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            if done or truncated:
                break
            state = next_state
        return total_reward
    

if __name__ == "__main__":
    test_env = gym.make(ENV_NAME)
    agent = Agent()
    writer = SummaryWriter(comment="-q-learning")

    iter_no = 0
    best_reward = 0.0
    while True:

        iter_no += 1
        for _ in range(SAMPLE_SIZE):
            s, a, r, next_s = agent.sample_env()
            agent.value_update(s, a, r, next_s)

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

