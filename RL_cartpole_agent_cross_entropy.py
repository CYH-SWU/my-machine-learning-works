import torch.nn as nn
import collections as coll
import torch
import numpy as np
import gymnasium as gym
import tensorboardX

'''使用交叉熵算法创建cartpole智能体'''

BATCH_SIZE = 16
PERCENTILY = 70
RANDOM = 50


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
        obs_v = torch.FloatTensor([obs])
        act_probas_v = sm(agent(obs_v))
        act_probas = act_probas_v.data.numpy()[0]# 从act_probas_v提取概率分布去除杂项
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
    rewards = list(map(lambda s: s.reward, batch))
    reward_bound = np.percentile(rewards, percentile)
    reward_mean = float(np.mean(rewards))

    train_obs = []
    train_act = []
    for reward, steps in batch:
        if reward < reward_bound:
            continue
        train_obs.extend(map(lambda s: s.observation, steps)) #使用extend追加
        train_act.extend(map(lambda s: s.action, steps))
    
    train_obs_v = torch.FloatTensor(train_obs)# 转换为tensor用于后续训练
    train_act_v = torch.LongTensor(train_act)# 不使用long会报错
    return train_obs_v, train_act_v, reward_bound, reward_mean


if __name__ == "__main__":
    max_episode_steps=7000
    goal_steps = 0.8 * max_episode_steps
    # 构建环境
    env = gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=max_episode_steps)
    env = gym.wrappers.RecordVideo(env, './videos/cartpole_agent')
    # 创建智能体
    obs_size = env.observation_space.shape[0]
    n_acitons = env.action_space.n
    agent = Agent(obs_size=obs_size, n_actions=n_acitons)
    # 创建交叉熵计算器
    objective = nn.CrossEntropyLoss()
    # 创建优化器
    optimizier = torch.optim.Adam(params=agent.parameters(), lr=0.01)
    # 创建tensorboard书写器
    writer = tensorboardX.SummaryWriter(comment='-cartpole')

    for iter_no, batch in enumerate(iterate_batches(
                    env, agent, BATCH_SIZE)):# enmuerate为迭代器,iter_no表示迭代次数
        obs_v, act_v, reward_b, reward_m = filter_batch(batch, PERCENTILY)
        # 开始训练
        optimizier.zero_grad()
        action_scores_v = agent(obs_v)
        loss_v = objective(action_scores_v, act_v)# 计算一个批次损失的平均值
        loss_v.backward()
        optimizier.step()

        print("%d: loss=%.3f, reward_mean=%.1f, rw_bound=%.1f" % (
        iter_no, loss_v.item(), reward_m, reward_b))
        writer.add_scalar("loss", loss_v.item(), iter_no)
        writer.add_scalar("reward_bound", reward_b, iter_no)
        writer.add_scalar("reward_mean", reward_m, iter_no)

        if reward_m > goal_steps:# 训练终止条件
            print("Solved!")
            break

    env.close()
    writer.close()
    
    
    try:
        from moviepy.editor import VideoFileClip, concatenate_videoclips
        import os

        video_folder = "./videos/cartpole_agent/"
        if os.path.exists(video_folder):
            video_files = sorted([f for f in os.listdir(video_folder) if f.endswith('.mp4')])
            if video_files:
                print("检测到 {} 个视频文件，正在合并...".format(len(video_files)))
                clips = [VideoFileClip(os.path.join(video_folder, f)) for f in video_files]
                final_clip = concatenate_videoclips(clips)
                output_path = os.path.join(video_folder, "combined_output.mp4")
                final_clip.write_videofile(output_path)
                print("合并完成，已保存至：{}".format(output_path))
            else:
                print("未找到视频文件，跳过合并。")
        else:
            print("视频文件夹不存在：{}".format(video_folder))
    except ImportError:
        print("未安装 moviepy,无法合并视频。请运行:pip install moviepy")





    

