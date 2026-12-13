import signal

from elegantrl_dq.train.replay_buffer import *
from elegantrl_dq.train.evaluator import *
from elegantrl_dq.utils.process_log import process_info


class Configs:
    def __init__(self, gpu_id=None, if_on_policy=False):
        self.cwd = time.strftime("%Y-%m-%d_%H-%M-%S",
                                 time.localtime())  # current work directory. cwd is None means set it automatically
        self.enemy_cwd = None
        self.if_train = True
        self.gpu_id = gpu_id  # choose the GPU for running. gpu_id is None means set it automatically
        self.rollout_num = 2  # the number of rollout workers (larger is not always faster)
        self.num_threads = 8  # cpu_num for evaluate model, torch.set_num_threads(self.num_threads)
        self.if_print_time = False
        '''Arguments for multi-processing'''
        self.if_multi_processing = True
        self.num_envs = 2
        self.new_processing_for_evaluation = False
        '''Arguments for env'''
        self.env_name = None
        self.env_config = None

        '''Arguments for training (off-policy)'''
        self.if_use_cnn = True
        self.if_share_network = True
        self.learning_rate = 1e-4
        self.soft_update_tau = 2 ** -8  # 2 ** -8 ~= 5e-3
        self.train_actor_step = 0
        self.gamma = 0.99  # discount factor of future rewards
        self.reward_scale = 2 ** 0  # an approximate target reward usually be closed to 256

        if if_on_policy:  # (on-policy)
            self.net_dim = 2 ** 9  # the network width
            self.batch_size = self.net_dim  # num of transitions sampled from replay buffer.
            self.repeat_times = 2 ** 4  # collect target_step, then update network
            self.target_step = 2 ** 12  # repeatedly update network to keep critic's loss small
            self.max_memo = self.target_step  # capacity of replay buffer
            self.if_per_or_gae = False  # GAE for on-policy sparse reward: Generalized Advantage Estimation.
        else:
            self.net_dim = 2 ** 8  # the network width
            self.batch_size = self.net_dim  # num of transitions sampled from replay buffer.
            self.target_step = 2 ** 10  # collect target_step, then update network
            self.repeat_times = 2 ** 0  # repeatedly update network to keep critic's loss small
            self.max_memo = 2 ** 17  # capacity of replay buffer
            self.if_per_or_gae = False  # PER for off-policy sparse reward: Prioritized Experience Replay.

        '''Arguments for evaluate'''
        self.stochastic_policy_or_deterministic = False
        self.eval_gap = 60 * 10  # evaluate the agent per eval_gap seconds
        self.eval_times = 2 ** 2  # evaluation times
        self.random_seed = 0  # initialize random seed in self.init_before_training()

        self.break_step = 2 ** 2  # break training after 'total_step > break_step'
        self.if_remove = False  # remove the cwd folder? (True, False, None:ask me)
        self.if_allow_break = True  # allow break training when reach goal (early termination)

        self.save_interval = 25  # save the model per how many times of evaluation

        '''Arguments for algorithm'''
        self.ratio_clip = 0.2  # ratio.clamp(1 - clip, 1 + clip)
        self.lambda_entropy = 0.0  # could be 0.02
        self.adaptive_entropy = True
        self.dual_clip = False
        self.lambda_gae_adv = 0.98

        '''Arguments for self play '''
        self.self_play = True
        # self play mode:
        # naive self play: 0
        # history self play : 1
        # PSRO: 2
        self.self_play_mode = 1
        self.model_pool_capacity_historySP = 100
        self.delta_historySP = 1.0
        self.fix_evaluation_enemy_policy = True
        self.enemy_act_update_interval = 0
        self.enemy_stochastic_policy = True

        '''Arguments for extra state for critic '''
        self.use_extra_state_for_critic = True
        self.use_action_prediction = True

        '''Arguments for frame stack'''
        self.frame_stack_num = 4
        self.history_action_stack_num = 3

        '''Arguments for RNN'''
        self.if_use_rnn = True
        self.LSTM_or_GRU = False
        self.use_gate_residual_rnn = False
        self.rnn_hidden_size = 256
        self.sequence_length = 2 ** 3

        '''Arguments for wandb'''
        self.if_wandb = True
        self.wandb_user = 'dujinqi'
        self.wandb_notes = 'lidar'
        self.wandb_name = 'HFO-SERPPO' + '_seed_' + str(self.random_seed)
        self.wandb_group = None  # 是否障碍物地图
        self.wandb_job_type = None  # 是否神经网络控制的敌人


class Arguments:
    def __init__(self, agent=None, env=None, gpu_id=None, if_on_policy=False):
        self.agent = agent  # Deep Reinforcement Learning algorithm
        self.env = env  # the environment for training
        self.env_eval = None  # the environment for evaluating
        self.config = Configs(gpu_id=gpu_id, if_on_policy=if_on_policy)

    def init_before_training(self, process_id=0):
        self.config.env_name = self.env.env_name
        self.config.env_config = self.env.args.get_dict()

        if self.config.env_config['enable_blocks']:
            self.config.wandb_group = 'ObstacleMap'
        else:
            self.config.wandb_group = 'NoObstacleMap'
        self.config.wandb_job_type = 'conv_' if self.config.if_use_cnn else ''
        self.config.wandb_job_type += 'sharedAC' if self.config.if_share_network else 'separatedAC'

        # ppo
        if hasattr(self.agent, 'ratio_clip'):
            self.agent.ratio_clip = self.config.ratio_clip
        if hasattr(self.agent, 'lambda_entropy'):
            self.agent.lambda_entropy = self.config.lambda_entropy
        if hasattr(self.agent, 'lambda_gae_adv'):
            self.agent.lambda_gae_adv = self.config.lambda_gae_adv

        if self.agent is None:
            raise RuntimeError('\n| Why agent=None? Assignment args.agent = AgentXXX please.')
        if not hasattr(self.agent, 'init'):
            raise RuntimeError('\n| Should be agent=AgentXXX() instead of agent=AgentXXX')
        if self.env is None:
            raise RuntimeError('\n| Why env=None? Assignment args.env = XxxEnv() please.')
        if isinstance(self.env, str) or not hasattr(self.env, 'env_name'):
            raise RuntimeError('\n| What is env.env_name? use env=PreprocessEnv(env). It is a Wrapper.')

        '''set None value automatically'''
        if self.config.gpu_id is None:  # set gpu_id as '0' in default
            self.config.gpu_id = '0'

        if self.config.cwd is None:
            agent_name = self.agent.__class__.__name__
            self.config.cwd = f'./{self.env.env_name}_{agent_name}'

        if process_id == 0:
            print(f'| GPU id: {self.config.gpu_id}, cwd: {self.config.cwd}')

            import shutil  # remove history according to bool(if_remove)
            if self.config.if_remove is None:
                self.config.if_remove = bool(input("PRESS 'y' to REMOVE: {}? ".format(self.config.cwd)) == 'y')
            if self.config.if_remove:
                shutil.rmtree(self.config.cwd, ignore_errors=True)
                print("| Remove history")
            # os.makedirs(self.cwd, exist_ok=True)
        least_target_step = self.config.num_envs * self.config.env_config['episode_step']
        agent_num = 0
        if 'src.agents.rl_trainer' in self.config.env_config['red_agents_path']:
            agent_num += self.config.env_config['robot_r_num']
        if 'src.agents.rl_trainer' in self.config.env_config['blue_agents_path']:
            agent_num += self.config.env_config['robot_b_num']
        assert self.config.target_step > agent_num*least_target_step, "too small target_step, some bug will happen"
        import random
        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)
        torch.manual_seed(self.config.random_seed)
        torch.set_num_threads(self.config.num_threads)
        torch.set_default_dtype(torch.float32)

        gpu_id = self.config.gpu_id[process_id] if isinstance(self.config.gpu_id, list) else self.config.gpu_id
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

        '''self play'''
        if self.config.self_play and self.config.self_play_mode == 1:
            assert 'src.agents.rl_trainer' not in self.config.env_config['blue_agents_path'], 'opponent should not be rl trainer'

        '''action prediction'''
        if not self.config.use_extra_state_for_critic:
            assert not self.config.use_action_prediction
        else:
            assert self.config.use_action_prediction

def train_and_evaluate(args):
    args.init_before_training()

    '''basic arguments'''
    cwd = os.path.join('./results/models/', args.config.cwd)
    cwd = os.path.normpath(cwd)
    if args.config.enemy_cwd:
        enemy_cwd = os.path.join('./results/models/', args.config.enemy_cwd)
        enemy_cwd = os.path.normpath(enemy_cwd)
        if_build_enemy_act = True
    else:
        enemy_cwd = None
        if_build_enemy_act = False
    env = args.env
    env_eval = args.env_eval
    if_wandb = args.config.if_wandb
    if_print_time = args.config.if_print_time
    agent = args.agent
    gpu_id = args.config.gpu_id
    if_multi_processing = args.config.if_multi_processing
    new_processing_for_evaluation = args.config.new_processing_for_evaluation
    configs = args.config

    if_train = args.config.if_train
    if if_train:
        os.makedirs(cwd, exist_ok=True)
        if if_wandb and not new_processing_for_evaluation:
            import wandb
            '''保存数据'''
            log_dir = Path("./results/wandb_logs") / args.env.env_name / 'NoObstacle' / 'ppo'
            os.makedirs(log_dir, exist_ok=True)
            wandb_run = wandb.init(config=configs,
                                   project=configs.env_name,
                                   entity=configs.wandb_user,
                                   notes=configs.wandb_notes,
                                   name=configs.wandb_name,
                                   group=configs.wandb_group,
                                   dir=log_dir,
                                   job_type=configs.wandb_job_type,
                                   reinit=True)
            wandb_run.config.update(configs.env_config)
        else:
            wandb_run = None
    else:
        wandb_run = None
    if wandb_run is None:
        wandb_run = getattr(args, 'local_logger', None)
    '''training arguments'''
    net_dim = args.config.net_dim
    if_use_cnn = args.config.if_use_cnn
    if_use_conv1D = args.env.args.use_lidar
    if_share_network = args.config.if_share_network
    # max_memo = args.config.max_memo
    break_step = args.config.break_step
    batch_size = args.config.batch_size
    target_step = args.config.target_step
    repeat_times = args.config.repeat_times
    repeat_times_policy = args.config.repeat_times_policy
    learning_rate = args.config.learning_rate
    if_per_or_gae = args.config.if_per_or_gae
    enemy_act_update_interval = args.config.enemy_act_update_interval
    enemy_stochastic_policy = args.config.enemy_stochastic_policy
    adaptive_entropy = args.config.adaptive_entropy
    dual_clip = args.config.dual_clip

    # 有关上帝视角critic：
    action_prediction_dim = args.env.action_dim.copy()
    action_prediction_dim += 1
    extra_state_kwargs = {'use_extra_state_for_critic': args.config.use_extra_state_for_critic,
                          'use_action_prediction': args.config.use_action_prediction,
                          'agent_num': args.env.args.robot_r_num + args.env.args.robot_b_num,
                          'action_prediction_dim': action_prediction_dim}
    '''frame stack'''
    frame_stack_num = args.config.frame_stack_num
    history_action_stack_num = args.config.history_action_stack_num
    '''self play'''
    self_play = args.config.self_play
    self_play_mode = args.config.self_play_mode
    delta_historySP = args.config.delta_historySP
    model_pool_capacity_historySP = args.config.model_pool_capacity_historySP
    fix_evaluation_enemy_policy = args.config.fix_evaluation_enemy_policy
    '''RNN'''
    if_use_rnn = args.config.if_use_rnn
    LSTM_or_GRU = args.config.LSTM_or_GRU
    rnn_hidden_size = args.config.rnn_hidden_size
    sequence_length = args.config.sequence_length

    gamma = args.config.gamma
    reward_scale = args.config.reward_scale
    soft_update_tau = args.config.soft_update_tau
    # 开始训练actor的step
    train_actor_step = args.config.train_actor_step
    '''evaluating arguments'''
    show_gap = args.config.eval_gap
    eval_times = args.config.eval_times
    save_interval = args.config.save_interval
    stochastic_policy_or_deterministic = args.config.stochastic_policy_or_deterministic

    # Keep args for local progress callbacks and the wall-time budget.

    '''init: environment'''
    # env.render()
    # env_eval.render()
    if not if_multi_processing or not if_train:
        env_eval.render()
    max_step = env.max_step
    env.init(frame_stack_num, history_action_stack_num, if_use_cnn)
    env_eval.init(frame_stack_num, history_action_stack_num, if_use_cnn)

    state_dim = env.state_dim
    observation_matrix_shape = env.observation_matrix_shape
    action_dim = env.action_dim
    if_discrete = env.if_discrete
    if_multi_discrete = env.if_multi_discrete
    '''train args'''
    train_args = {'adaptive_entropy': adaptive_entropy,
                  'dual_clip': dual_clip}
    '''selfPlay args'''
    self_play_args = {'self_play': self_play,
                      'if_build_enemy_act': if_build_enemy_act,
                      'enemy_policy_share_memory': not fix_evaluation_enemy_policy and new_processing_for_evaluation,
                      'enemy_act_update_interval': enemy_act_update_interval,
                      'self_play_mode': self_play_mode,
                      'delta_historySP': delta_historySP,
                      'model_pool_capacity_historySP': model_pool_capacity_historySP,
                      'enemy_stochastic_policy': enemy_stochastic_policy}

    '''RNN kwargs'''
    rnn_kwargs = {'if_use_rnn': if_use_rnn,
                  'LSTM_or_GRU': LSTM_or_GRU,
                  'rnn_hidden_size': rnn_hidden_size,
                  'sequence_length': sequence_length}
    '''Evaluation kwargs'''
    evaluation_kwargs = {'cwd': cwd,
                         'eval_times': eval_times,
                         'eval_gap': show_gap,
                         'save_interval': save_interval,
                         'stochastic_policy_or_deterministic': stochastic_policy_or_deterministic}
    '''init: Agent, ReplayBuffer, Evaluator'''
    total_trainers_envs = agent.init(net_dim, state_dim, action_dim, learning_rate, gamma=gamma,
                                     if_use_gae=if_per_or_gae, max_step=max_step,
                                     if_use_conv1D=if_use_conv1D,
                                     env=env, if_use_cnn=if_use_cnn,
                                     if_share_network=if_share_network, if_new_proc_eval=new_processing_for_evaluation,
                                     observation_matrix_shape=observation_matrix_shape, **train_args,
                                     **self_play_args, **extra_state_kwargs, **rnn_kwargs, **evaluation_kwargs)

    buffer_len = target_step + max_step
    async_evaluator = evaluator = None

    if if_multi_processing and if_train:
        buffer = PlugInReplayBuffer(env=env, max_len=buffer_len, state_dim=state_dim,
                                    total_trainers_envs=total_trainers_envs,
                                    action_dim=action_dim, observation_matrix_shape=observation_matrix_shape,
                                    if_discrete=if_discrete, if_multi_discrete=if_multi_discrete,
                                    if_use_cnn=if_use_cnn,
                                    **extra_state_kwargs, **rnn_kwargs)
    else:
        buffer = ReplayBuffer(max_len=buffer_len, state_dim=state_dim, action_dim=action_dim,
                              if_discrete=if_discrete, if_multi_discrete=if_multi_discrete)
    '''prepare for training'''
    agent.save_load_model(cwd=cwd, if_save=False)  # 读取上一次训练模型
    if if_build_enemy_act:
        agent.load_enemy_model(cwd=enemy_cwd)
    total_step = getattr(args, 'initial_steps', 0)
    initial_step = total_step
    time_limit_seconds = getattr(args, 'time_limit_seconds', None)
    stop_reason = 'step_limit'
    '''testing'''
    if not if_train:
        while True:
            agent.evaluate(env_eval, if_save=False)
    '''start training'''
    if_train_actor = False if train_actor_step > 0 else True
    start_training = time.perf_counter()
    while if_train:
        if if_print_time:
            start_explore = time.perf_counter()
        with torch.no_grad():
            logging_list, step = agent.explore_env(env, target_step, reward_scale, buffer)
        if if_print_time:
            print(f'| ExploreUsedTime: {time.perf_counter() - start_explore:.0f}s')
            # if time.perf_counter() - start_explore > 50:
            #     break
            start_update_net = time.perf_counter()
        # steps = buffer.extend_buffer_from_list(trajectory_list)
        total_step += step
        if total_step > train_actor_step and not if_train_actor:
            if_train_actor = True
        logging_tuple = agent.update_net(buffer, batch_size, repeat_times, repeat_times_policy, soft_update_tau,
                                         if_train_actor)
        if if_print_time:
            print(f'| UpdateNetUsedTime: {time.perf_counter() - start_update_net:.0f}s')
            start_evaluate = time.perf_counter()
        logging_tuple = list(logging_tuple)
        logging_tuple += logging_list
        with torch.no_grad():
            if not new_processing_for_evaluation:
                agent.evaluate(env_eval, steps=total_step, log_tuple=logging_tuple, logger=wandb_run)
            else:
                async_evaluator.update(total_step, logging_tuple)
            timed_out = time_limit_seconds is not None and time.perf_counter() - start_training >= time_limit_seconds
            stopped = os.path.exists(f'{cwd}/stop')
            stop_reason = 'time_limit' if timed_out else ('stop_file' if stopped else 'step_limit')
            if_train = not (total_step >= break_step or stopped or timed_out)
        if hasattr(args, 'on_iteration'):
            args.on_iteration(total_step, agent, time.perf_counter() - start_training)

        if if_print_time:
            print(f'| EvaluateUsedTime: {time.perf_counter() - start_evaluate:.0f}s')
            print(process_info())
    agent.save_load_model(cwd=cwd, if_save=True)
    torch.save(agent.act_optimizer.state_dict(), os.path.join(cwd, 'actor_optimizer.pth'))
    if not agent.if_share_network:
        torch.save(agent.cri_optimizer.state_dict(), os.path.join(cwd, 'critic_optimizer.pth'))
    print(f'| **** Training Finished **** | UsedTime: {time.perf_counter() - start_training:.0f}s | SavedDir: {cwd}')
    env.stop()
    if env_eval is not None and env_eval is not env:
        env_eval.stop()
    if wandb_run:
        wandb_run.finish()
    return {'total_steps': int(total_step), 'elapsed_seconds': time.perf_counter() - start_training,
            'model_directory': cwd, 'device': str(agent.device),
            'session_steps': int(total_step - initial_step), 'stop_reason': stop_reason}
