import ptan
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import gym 
from torch.utils.tensorboard import SummaryWriter
import argparse

'''使用n步dqn与double dqn以及ptan高级强化学习库训练的cartpole模型'''


STEPS = 3
GAMMA = 0.95
REPLAY_SIZE = 100
BATCH_SIZE = 16
TGT_NET_SYNC = 5
EPS_DECAY = 0.99  # epsilon 衰减因子
DEFAULT_ENV_NAME = "CartPole-v1"

class Net(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()
        self.agent = nn.Sequential(
            nn.Linear(obs_size, 10),
            nn.ReLU(),
            nn.Linear(10, 128),
            nn.ReLU(),
            nn.Linear(128, 50),
            nn.ReLU(),
            nn.Linear(50, n_actions)  # 不加入softmax配合交叉熵
        )

    def forward(self, x):
        return self.agent(x)
    

def unpack_batch(batch:list[ptan.experience.ExperienceFirstLast]):
    states, actions, rewards, dones, last_states = \
    [], [], [], [], []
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

    return np.array(states, copy=False),\
           np.array(actions),\
           np.array(rewards, dtype=np.float32),\
           np.array(dones, dtype=np.uint8),\
           np.array(last_states, copy=False)

def calc_loss_dqn(batch, net, tgt_net, gamma, device='cpu', double=True):
    states, actions, rewards, dones, next_states = \
        unpack_batch(batch)
    
    states_v = torch.tensor(states).to(device)
    actions_v = torch.tensor(actions).to(device)
    rewards_v = torch.tensor(rewards).to(device)
    dones_mask = torch.tensor(dones, dtype=torch.bool).to(device)
    next_states_v = torch.tensor(next_states).to(device)

    state_action_vals = net(states_v).\
        gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        if double:
            next_state_actions = net(next_states_v).max(1)[1]
            next_state_vals = tgt_net.target_model(next_states_v)
            next_state_vals = next_state_vals.gather(1, \
                        next_state_actions.unsqueeze(-1)).squeeze(-1)
        else:
            next_state_vals = tgt_net.target_model(next_states_v).max(1)[0]
        next_state_vals[dones_mask] = 0.0
    
    bellman_vals = rewards_v + gamma * next_state_vals
    return nn.MSELoss()(state_action_vals, bellman_vals)


if __name__ == '__main__':
    # 初始化 TensorBoard writer
    writer = SummaryWriter(comment="-cartpole-dqn")

    max_episode_steps = 15000
    env = gym.make(DEFAULT_ENV_NAME, max_episode_steps=max_episode_steps)
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = Net(obs_size, n_actions)
    tgt_net = ptan.agent.TargetNet(net)

    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=0.1)
    agent = ptan.agent.DQNAgent(net, selector)

    exp_source = ptan.experience.ExperienceSourceFirstLast(env, agent, gamma=GAMMA, steps_count=STEPS)
    buffer = ptan.experience.ExperienceReplayBuffer(exp_source, buffer_size=REPLAY_SIZE)

    optimizer = torch.optim.Adam(params=net.parameters(), lr=0.01)

    step = 0
    episode = 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", default=False,
                        action="store_true", help="Enable cuda")
    parser.add_argument("--env", default=DEFAULT_ENV_NAME,
                        help="Name of the environment, default=" +
                             DEFAULT_ENV_NAME)
    args = parser.parse_args()
    device = torch.device("cuda" if args.cuda else "cpu")
    # device = torch.device('cuda' if torch.cuda._is_available() else 'cpu')

    while True:
        step += 1
        buffer.populate(1)
        solved = False

        for reward, steps in exp_source.pop_rewards_steps():
            episode += 1
            print(f"{step} episode {episode}, reward={reward:.3f}, epsilon={selector.epsilon:.3f}")
            writer.add_scalar("episode_reward", reward, episode)
            writer.add_scalar("epsilon", selector.epsilon, episode)
            solved = reward > 1000

        if solved:
            print("Solved!!!")
            break

        if len(buffer) < 2 * BATCH_SIZE:
            continue

        batch = buffer.sample(batch_size=BATCH_SIZE)
        optimizer.zero_grad()
        loss_v = calc_loss_dqn(batch, net, tgt_net, GAMMA**STEPS, device)
        loss_v.backward()
        optimizer.step()
        selector.epsilon *= EPS_DECAY

        writer.add_scalar("loss", loss_v.item(), step)

        if step % TGT_NET_SYNC == 0:
            tgt_net.sync()

    writer.close()