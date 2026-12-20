import sys

from elegantrl_dq.envs.env import *
from elegantrl_dq.agents.AgentPPO import *
from elegantrl_dq.train.run import *


def build_args(num_envs=10, eval_num_envs=None, seed=1, opponent_paths=None):
    from robomaster2D.envs.options import Parameters
    env_args = Parameters()
    if opponent_paths is not None:
        env_args.blue_agents_path = list(opponent_paths)
        env_args.eval_blue_agents_path = list(opponent_paths)
        env_args.reset_controller_state = bool({'src.agents.elite_enemy', 'src.agents.elite_v9_enemy', 'src.agents.elite_v8_enemy', 'src.agents.elite_v7_enemy', 'src.agents.elite_v6_enemy', 'src.agents.elite_v5_enemy', 'src.agents.elite_v4_enemy', 'src.agents.elite_v3_enemy', 'src.agents.elite_v2_enemy'}.intersection(opponent_paths))
    args = Arguments(if_on_policy=True)  # hyper-parameters of on-policy is different from off-policy
    env_name = 'Robomaster-v0'
    args.config.if_multi_processing = True
    args.config.new_processing_for_evaluation = False
    args.config.num_envs = num_envs
    args.config.if_wandb = False

    args.config.reward_scale = 2 ** -1
    args.config.net_dim = 256
    args.config.gamma = 0.998
    args.config.batch_size = 2 ** 13
    args.config.repeat_times = 4
    args.config.repeat_times_policy = 4
    args.config.target_step = 2 ** 16
    args.config.learning_rate = 2e-4
    args.config.adaptive_entropy = False
    args.config.lambda_entropy = 0.0

    args.config.if_per_or_gae = True
    args.config.if_allow_break = False
    args.config.break_step = 100000000

    args.config.random_seed = seed

    args.config.eval_times = 20

    args.config.if_use_cnn = True
    args.config.if_use_rnn = True
    args.config.LSTM_or_GRU = True
    args.config.sequence_length = 8
    args.config.if_share_network = False

    args.config.if_print_time = True
    args.config.if_train = True

    args.config.self_play = False
    args.config.enemy_act_update_interval = 2 ** 12
    args.config.model_pool_capacity_historySP = 1000
    args.config.delta_historySP = 1.0
    args.config.enemy_stochastic_policy = True

    args.config.use_extra_state_for_critic = False
    args.config.use_action_prediction = False

    args.config.frame_stack_num = 1
    args.config.history_action_stack_num = 0
    # args.config.cwd = '2022-12-12_16-11-15'
    # args.config.enemy_cwd = 'vsAStar'
    args.agent = MultiEnvDiscretePPO()
    args.env = VecEnvironments(env_name, args.config.num_envs, seed_offset=seed, env_args=env_args,
                               pseudo_step=1 if args.config.use_action_prediction else 0)
    args.config.eval_gap = 60 * 3
    args.env_eval = VecEnvironments(env_name, eval_num_envs or num_envs, seed_offset=seed + 100, env_args=env_args)
    args.agent.cri_target = False
    return args


def demo_discrete_action():
    train_and_evaluate(build_args())


if __name__ == '__main__':
    demo_discrete_action()
