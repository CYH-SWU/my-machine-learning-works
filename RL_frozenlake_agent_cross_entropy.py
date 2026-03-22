import torch.nn as nn
import collections as coll
import torch
import numpy as np
import gymnasium as gym
import tensorboardX

'''使用交叉熵算法训练frozenlake(光滑版)智能体'''

BATCH_SIZE = 200# 需要很多随机步才可能成功一次
PERCENTILY = 92
GAMMA = 0.95



# 使用onehot编码消除环境的数值关系
class DiscreteOneHotWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super(DiscreteOneHotWrapper, self).__init__(env)
        assert isinstance(env.observation_space,
                          gym.spaces.Discrete)

        shape = (env.observation_space.n, )
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, shape, dtype=np.float32)

    def observation(self, observation):
        res = np.copy(self.observation_space.low)
        res[observation] = 1.0
        return res
    

class Agent(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()
        self.agent = nn.Sequential(
            nn.Linear(obs_size, 10), 
            nn.ReLU(),
            nn.Linear(10, 128), 
            nn.ReLU(), 
            nn.Linear(128, 50), 
            nn.ReLU(), 
            nn.Linear(50, n_actions)# 不加入softmax配合交叉熵
        )


    def forward(self, x):
        return self.agent(x)
    
Episode = coll.namedtuple('Episode', field_names=['reward', 'steps'])
EpisodeStep = coll.namedtuple('EpisodeStep', field_names=['observation', 'action'])

def iterate_batches(env, agent, batch_size):
    batch = []
    episode_reward = 0.0
    episode_steps = []
    obs, info = env.reset()
    sm = nn.Softmax(dim=1)

    while True:
        # agent与env进行交互产生单个片段
        obs_v = torch.FloatTensor([obs])# 使obs满足神经网络的(batch， batchsize)结构
        act_probas_v = sm(agent(obs_v))# act_probas_v的shape为(1， -1)
        act_probas = act_probas_v.detach().numpy()[0]# detach断开计算图用于变为numpy数组
        action = np.random.choice(len(act_probas), p=act_probas)# 按照概率分布随机获取动作
        next_obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        step = EpisodeStep(observation=obs, action=action)
        episode_steps.append(step)

        if done or truncated:
            e = Episode(reward=episode_reward, steps=episode_steps)
            batch.append(e)
            # 复原
            episode_reward = 0.0
            episode_steps = []
            next_obs, info = env.reset()
            if len(batch) == BATCH_SIZE:
                yield batch
                batch = []
        obs = next_obs

def filter_batch(batch, percentile):# 筛选合格的训练片段
    filter_fun = lambda s: s.reward * (GAMMA ** len(s.steps))
    disc_rewards = list(map(filter_fun, batch))
    reward_bound = np.percentile(disc_rewards, percentile)

    train_obs = []
    train_act = []
    elite_batch = []
    for example, discounted_reward in zip(batch, disc_rewards):
        if discounted_reward > reward_bound:
            train_obs.extend(map(lambda step: step.observation, example.steps))
            train_act.extend(map(lambda step: step.action, example.steps))
            elite_batch.append(example)# 保留合格的精英片段
    return elite_batch, train_obs, train_act, reward_bound


if __name__ == "__main__":
    max_episode_steps=80
    goal_steps = 0.7
    # 构建环境
    env = gym.make('FrozenLake-v1', render_mode="rgb_array", max_episode_steps=max_episode_steps, is_slippery=False)
    env = DiscreteOneHotWrapper(env)
    env = gym.wrappers.RecordVideo(env, './videos/RL_frozenlake_agent')
    # 创建智能体
    obs_size = env.observation_space.shape[0]
    n_acitons = env.action_space.n
    agent = Agent(obs_size=obs_size, n_actions=n_acitons)
    # 创建交叉熵计算器
    objective = nn.CrossEntropyLoss()
    # 创建优化器
    optimizier = torch.optim.Adam(params=agent.parameters(), lr=0.001)
    # 创建tensorboard书写器
    writer = tensorboardX.SummaryWriter(comment='-frozenlake')

    full_batch = []
    for iter_no, batch in enumerate(iterate_batches(
                    env, agent, BATCH_SIZE)):# enmuerate为迭代器,iter_no表示迭代次数
        reward_mean = float(np.mean(list(map(
            lambda s: s.reward, batch))))
        full_batch, obs, acts, reward_bound = filter_batch(full_batch + batch, PERCENTILY)# 更新精英片段
        if not full_batch:
            continue
        obs_v = torch.FloatTensor(obs)
        acts_v = torch.LongTensor(acts)
        full_batch = full_batch[-500:]# 只保留前500个，不满500则保留全部
        # 开始训练
        optimizier.zero_grad()
        action_scores_v = agent(obs_v)
        loss_v = objective(action_scores_v, acts_v)# 计算一个批次损失的平均值
        loss_v.backward()
        optimizier.step()

        print("%d: loss=%.3f, reward_mean=%.1f, rw_bound=%.1f" % (
        iter_no, loss_v.item(), reward_mean, reward_bound))
        writer.add_scalar("loss", loss_v.item(), iter_no)
        writer.add_scalar("reward_bound", reward_bound, iter_no)
        writer.add_scalar("reward_mean", reward_mean, iter_no)

        if reward_mean >= goal_steps:# 训练终止条件
            print("Solved!")
            break
        if iter_no >= 2000:
            print("ALL OVER!")
            break

    env.close()
    writer.close()
    
    
    