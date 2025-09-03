#! /usr/bin/env python
# import dmcgym

import gym
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags
import numpy as np


import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MUJOCO_GL'] = 'egl'


from jaxrl5.agents import ScoreMatchingLearner, TD3Learner, SACLearner, MaxEntropyLearner
from jaxrl5.data import ReplayBuffer
from jaxrl5.evaluation import evaluate
from jaxrl5.wrappers import wrap_gym
from jaxrl5.wrappers.wandb_video import WANDBVideo

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "MaxEntDP", "wandb project name.")
flags.DEFINE_string("run_name", "", "wandb run name.")
flags.DEFINE_string("env_name", "cartpole_balance", "Environment name.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("eval_episodes", 10, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 1000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 10000, "Eval interval.")
flags.DEFINE_integer("batch_size", 256, "Mini batch size.")
flags.DEFINE_integer("max_steps", int(1e6), "Number of training steps.")
flags.DEFINE_integer(
    "start_training", int(1e4), "Number of training steps to start training."
)
flags.DEFINE_boolean("tqdm", True, "Use tqdm progress bar.")
flags.DEFINE_boolean("wandb", True, "Use wandb")
flags.DEFINE_boolean("no_reset_env", False, "Turn off environment resets")
flags.DEFINE_boolean("save_video", False, "Save videos during evaluation.")
flags.DEFINE_integer("utd_ratio", 1, "Update to data ratio.")
flags.DEFINE_float("scale_max_return", 0.0, "Optimal return estimation scale relative to MaxEntDP.")
flags.DEFINE_float("gage_init_std", 0.0, "Sigma0 for gage.")
flags.DEFINE_boolean("use_gage", False, "Use gage")
config_flags.DEFINE_config_file(
    "config",
    "configs/score_matching_config.py",
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

max_returns = {
    "Humanoid-v3": 5000.0,
    "Ant-v3": 5500.0,
    "Walker2d-v3": 4800.0,
    "HalfCheetah-v3": 11000.0,
    "Hopper-v3": 3600.0,
    "Swimmer-v3": 90.0,
}


def main(_):
    if FLAGS.wandb:
        if FLAGS.run_name != "":
            wandb.init(project=FLAGS.project_name, name=FLAGS.run_name, tags=[FLAGS.run_name])
        else:
            wandb.init(project=FLAGS.project_name)
        wandb.config.update(FLAGS)

    if FLAGS.use_gage:
        FLAGS.config.init_temperature = 0.0

    # suite, task = FLAGS.env_name.split('_')
    # env = dmc2gym.make(domain_name=suite, task_name=task, seed=1)
    env = gym.make(FLAGS.env_name)
    env = wrap_gym(env, rescale_actions=True)
    env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=1)
    # note that video is currently crazy when we turn off environment resets
    if FLAGS.wandb and FLAGS.save_video and not FLAGS.no_reset_env:
        env = WANDBVideo(env)
    env.seed(FLAGS.seed)
    env.action_space.seed(FLAGS.seed)

    print('Evironment info:')
    print(env.observation_space)
    print(env.action_space)

    # eval_env = dmc2gym.make(domain_name=suite, task_name=task, seed=1)
    eval_env = gym.make(FLAGS.env_name)
    eval_env = wrap_gym(eval_env, rescale_actions=True)
    eval_env.seed(FLAGS.seed + 42)

    kwargs = dict(FLAGS.config)
    model_cls = kwargs.pop("model_cls")
    agent = globals()[model_cls].create(
        FLAGS.seed, env.observation_space, env.action_space, **kwargs
    )

    replay_buffer = ReplayBuffer(
        env.observation_space, env.action_space, FLAGS.max_steps
    )
    replay_buffer.seed(FLAGS.seed)

    observation, done = env.reset(), False

    # gage
    goal_achievement = 0.0
    max_return = FLAGS.scale_max_return * max_returns[FLAGS.env_name]
    if FLAGS.use_gage:
        agent = agent.replace(log_std_min = np.log(FLAGS.gage_init_std * (1-goal_achievement)))

    for i in tqdm.tqdm(
        range(1, FLAGS.max_steps + 1), smoothing=0.1, disable=not FLAGS.tqdm
    ):
        if i < FLAGS.start_training:
            action = env.action_space.sample()
        else:
            # print(observation)
            action, agent = agent.sample_actions(observation)
            action = np.asarray(action)
        next_observation, reward, done, info = env.step(action)

        if not done or "TimeLimit.truncated" in info:
            mask = 1.0
        else:
            mask = 0.0

        replay_buffer.insert(
            dict(
                observations=observation,
                actions=action,
                rewards=reward,
                masks=mask,
                dones=done,
                next_observations=next_observation,
            )
        )
        observation = next_observation

        if done:
            goal_achievement = min(0.95*goal_achievement + 0.05*info["episode"]["r"]/max_return, 0.99)
            if FLAGS.use_gage:
                agent = agent.replace(log_std_min = np.log(FLAGS.gage_init_std * (1-goal_achievement)))
            if not FLAGS.no_reset_env:
                observation, done = env.reset(), False

                if FLAGS.wandb:
                    for k, v in info["episode"].items():
                        decode = {"r": "return", "l": "length", "t": "time"}
                        wandb.log({f"training/{decode[k]}": v}, step=i)
            else:
                done = False

                if FLAGS.wandb and i % FLAGS.log_interval == 0:
                    for k, v in info["episode"].items():
                        decode = {"r": "return", "l": "length", "t": "time"}
                        wandb.log({f"training/{decode[k]}": v}, step=i)
            

        if i >= FLAGS.start_training:
            batch = replay_buffer.sample(FLAGS.batch_size * FLAGS.utd_ratio)
            agent, update_info = agent.update(batch, FLAGS.use_gage)


            if FLAGS.wandb and i % FLAGS.log_interval == 0:
                for k, v in update_info.items():
                    wandb.log({f"training/{k}": v}, step=i)

        if FLAGS.wandb and i % FLAGS.eval_interval == 0:
            eval_info = evaluate(
                agent,
                eval_env,
                num_episodes=FLAGS.eval_episodes,
                save_video=FLAGS.save_video,
            )
            for k, v in eval_info.items():
                wandb.log({f"evaluation/{k}": v}, step=i)

if __name__ == "__main__":
    app.run(main)
