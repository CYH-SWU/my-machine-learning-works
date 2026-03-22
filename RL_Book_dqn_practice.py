import gymnasium as gym
import torch
import torch.nn as nn
import math
import ptan
from tensorboardX import SummaryWriter
import numpy as np

'''环境版本冲突,该代码无法使用'''

GAP = 1
HIDDENS = 32
EPSILON = 1.0
BUFFER_CAPACITY = 10000
GAMMA = 0.95
STEPS = 3
BATCH_SIZE = 64
TGT_NET_SYNC = 50
IMPROVE_BASE_PERCENT = 0.5
DECAY = 0.98
BETA_START = 0.4
MAX_STEPS = 10000

class GymnasiumToGymWrapper(gym.Env):
    def __init__(self, env_id, **make_kwargs):
        self.env = gym.make(env_id, **make_kwargs)
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        self.metadata = self.env.metadata
        self.spec = self.env.spec
        self._seed = None

    def reset(self):
        obs, info = self.env.reset(seed=self._seed)
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return obs, reward, done, info

    def render(self, mode='human'):
        return self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed=None):
        self._seed = seed
        return [seed]

class Net(nn.Module):
    def __init__(self, input_shape, n_actions):
        super(Net, self).__init__()
        # 共享特征提取层
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(math.prod(input_shape), HIDDENS),
            nn.ReLU()
        )
        # 价值流（输出状态值 V）
        self.value = nn.Sequential(
            nn.Linear(HIDDENS, HIDDENS),
            nn.ReLU(),
            nn.Linear(HIDDENS, 1)
        )
        # 优势流（输出每个动作的优势 A）
        self.advantage = nn.Sequential(
            nn.Linear(HIDDENS, HIDDENS),
            nn.ReLU(),
            nn.Linear(HIDDENS, n_actions)
        )


    def forward(self, x):
        features = self.features(x)
        value = self.value(features)
        advantage = self.advantage(features)
        # Q(s,a) = V(s) + (A(s,a) - mean(A))
        qvals = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return qvals

def unpack_batch(batch):
    states, actions, rewards, dones, last_states = [], [], [], [], []
    for exp in batch:
        state = np.array(exp.state, copy=False)
        states.append(state)
        actions.append(exp.action)
        rewards.append(exp.reward)
        dones.append(exp.last_state is None)
        if exp.last_state is None:
            lstate = state
        else:
            lstate = np.array(exp.last_state, copy=False)
        last_states.append(lstate)
    return (np.array(states, copy=False),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.uint8),
            np.array(last_states, copy=False))

def calc_loss_dqn(batch, net, tgt_net, gamma, device='cpu', double=True):
    states, actions, rewards, dones, next_states = unpack_batch(batch)
    states_v = torch.tensor(states).to(device)
    actions_v = torch.tensor(actions).to(device)
    rewards_v = torch.tensor(rewards).to(device)
    dones_mask = torch.tensor(dones, dtype=torch.bool).to(device)
    next_states_v = torch.tensor(next_states).to(device)
    state_action_vals = net(states_v).gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        if double:
            next_state_actions = net(next_states_v).max(1)[1]
            next_state_vals = tgt_net.target_model(next_states_v)
            next_state_vals = next_state_vals.gather(1, next_state_actions.unsqueeze(-1)).squeeze(-1)
        else:
            next_state_vals = tgt_net.target_model(next_states_v).max(1)[0]
    next_state_vals[dones_mask] = 0.0
    bellman_vals = rewards_v + gamma * next_state_vals
    td_error = state_action_vals - bellman_vals
    return td_error

def evaluate_random_policy(env, episodes=100):
    rewards = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = env.action_space.sample()
            state, reward, done, info = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
    return np.mean(rewards)

if __name__ == "__main__":
    env = GymnasiumToGymWrapper('LunarLander-v3', render_mode=None)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(env.observation_space.shape, env.action_space.n)
    net.to(device)
    tgt_net = ptan.agent.TargetNet(net)
    tgt_net.target_model.to(device)
    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=EPSILON)
    agent = ptan.agent.DQNAgent(net, selector)

    exp_source = ptan.experience.ExperienceSourceFirstLast(env=env,
                                        agent=agent, gamma=GAMMA, steps_count=STEPS)

    exp_buffer = ptan.experience.PrioritizedReplayBuffer(
        experience_source=exp_source,
        buffer_size=BUFFER_CAPACITY,
        alpha=0.6,
    )

    writer = SummaryWriter(comment='-LunarLander_DQN')
    optimizer = torch.optim.Adam(params=net.parameters(), lr=0.0001)
    rewards = []

    R_random = evaluate_random_policy(env)
    goal_reward = (1 + IMPROVE_BASE_PERCENT) * R_random
    episode = 0
    step = 0
    beta = BETA_START
    solved = False

    while not solved:
        step += GAP
        exp_buffer.populate(GAP)

        for reward, _ in exp_source.pop_rewards_steps():
            episode += 1
            rewards.append(reward)
            writer.add_scalar("reward", reward, episode)
            reward_mean = np.mean(rewards[-100:])
            writer.add_scalar("reward_mean", reward_mean, episode)
            if reward_mean >= goal_reward:
                solved = True
                break

        if solved:
            break

        if step > MAX_STEPS:
            break

        if len(exp_buffer) < 2 * BATCH_SIZE:
            continue

        batch, indices, is_weights = exp_buffer.sample(BATCH_SIZE, beta=beta)
        optimizer.zero_grad()
        td_error = calc_loss_dqn(batch, net, tgt_net, GAMMA ** STEPS, device)
        is_weights_v = torch.tensor(is_weights, device=device)
        loss_per_sample = td_error ** 2
        loss_v = (is_weights_v * loss_per_sample).mean()

        loss_v.backward()
        optimizer.step()
        writer.add_scalar("loss", loss_v.item(), step)

        if step % TGT_NET_SYNC == 0:
            tgt_net.sync()

        selector.epsilon *= DECAY
        selector.epsilon = max(0, selector.epsilon)

        priorities = (td_error.detach().abs().cpu().numpy() + 1e-6)
        exp_buffer.update_priorities(indices, priorities)

        beta = min(1.0, BETA_START + (1.0 - BETA_START) * (step / MAX_STEPS))

    writer.close()
    env.close()