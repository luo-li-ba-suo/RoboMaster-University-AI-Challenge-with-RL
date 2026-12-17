"""The episode clock, PPO rollout and recurrent replay have independent boundaries."""
import random
import unittest

import gym
import numpy as np
import torch

from elegantrl_dq.agents.AgentPPO import MultiEnvDiscretePPO
from elegantrl_dq.envs.env import VecEnvironments
from elegantrl_dq.train.replay_buffer import PlugInReplayBuffer
from robomaster2D.envs.options import Parameters
from scripts.demo import build_args


class FullMatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        np.random.seed(5)
        random.seed(5)
        self.params = Parameters()
        self.params.start_bullet = [0] * 4
        self.params.no_dying = [True, True]
        self.params.render = False
        self.idle = [np.array([1, 1, 1, 0, 0]) for _ in range(2)] + [None, None]

    def test_versions_do_not_change_caller_or_each_other(self):
        v1 = gym.make('Robomaster-v1', args=self.params)
        self.addCleanup(v1.close)
        self.assertEqual(self.params.episode_step, 128)
        self.assertEqual(v1.args.episode_step, 0)
        self.assertIsInstance(v1.max_step, int)
        v0 = gym.make('Robomaster-v0', args=self.params)
        self.addCleanup(v0.close)
        self.assertEqual(v0.max_step, 128)
        for env, truncated in [(v0, True), (v1, False)]:
            env.reset()
            env.simulator.state.step = 127
            _, _, done, info = env.step(self.idle)
            self.assertEqual((done, info['pseudo_done']), (truncated, truncated))

    def test_trainer_and_evaluator_follow_selected_version(self):
        for name in ('Robomaster-v0', 'Robomaster-v1'):
            args = build_args(num_envs=1, env_id=name)
            self.addCleanup(args.env.stop)
            self.addCleanup(args.env_eval.stop)
            for env in (args.env, args.env_eval):
                self.assertEqual(env.env_name, name)
                self.assertEqual(env.args.episode_step, 128 if name.endswith('v0') else 0)

    def test_rollout_update_and_true_terminal(self):
        env = VecEnvironments('Robomaster-v1', 1, env_args=self.params)
        self.addCleanup(env.stop)
        env.init(1, 0, True)
        state = env.envs[0].simulator.state
        agent = MultiEnvDiscretePPO()
        features = dict(if_use_cnn=True, if_use_rnn=True, LSTM_or_GRU=True, rnn_hidden_size=16,
                        observation_matrix_shape=env.observation_matrix_shape,
                        use_extra_state_for_critic=False, use_action_prediction=False)
        trainers = agent.init(16, env.state_dim, env.action_dim, env=env, if_use_conv1D=True,
                              if_share_network=False, if_use_gae=True, sequence_length=8, **features)
        buffer = PlugInReplayBuffer(512, env.state_dim, env.action_dim, env.if_discrete,
                                    env.if_multi_discrete, env, trainers, **features)
        # 125 actions per robot places the robot boundary inside an 8-step replay chunk.
        with torch.no_grad():
            stats, steps = agent.explore_env(env, 250, 0.5, buffer)
            self.assertEqual((state.step, steps), (125, 250))
            self.assertEqual(stats, [None, None, None])
            before = np.array(agent.rnn_state_trainers[0][0]).copy()
            self.assertGreater(np.linalg.norm(before), 0)
            obs, actions, returns, old, _, radar, memory, _, carry = agent.prepare_buffer(buffer)
            self.assertEqual(carry.flatten()[124].item(), 0.)
            replay, _ = agent.act.get_logprob_entropy(obs, actions, radar, memory, carry)
            torch.testing.assert_close(replay, old, atol=1e-5, rtol=1e-5)
            # Breaking recurrent replay between robots must not drop the bootstrap.
            tail = agent.cri(torch.as_tensor(agent.state[0][0][0][None], device=agent.device,
                                             dtype=torch.float32),
                             torch.as_tensor(agent.state[0][0][1][None], device=agent.device,
                                             dtype=torch.float32))
            self.assertAlmostEqual(returns.flatten()[124].item(),
                                   buffer.buf_other[0][0][124, 0] + agent.gamma * tail.item(), places=4)
        losses = agent.update_net(buffer, 32, 1, 1, 0.01)
        self.assertTrue(np.isfinite(losses).all())
        with torch.no_grad():
            agent.explore_env(env, 8, 0.5, buffer)
            self.assertEqual(state.step, 129)
            np.testing.assert_array_equal(buffer.buf_rnn_state[0][0][0], before[0])
            np.testing.assert_array_equal(buffer.buf_LSTM_cell[0][0][0], before[1])
            self.assertFalse(agent.info_dict[0]['pseudo_done'])
            state.time = 1
            state.frame = 140
            stats, _ = agent.explore_env(env, 2, 0.5, buffer)
            self.assertEqual(state.step, 0)
            self.assertFalse(agent.info_dict[0]['pseudo_done'])
            self.assertIsNotNone(stats[1])
            self.assertFalse(np.any(agent.rnn_state_trainers[0][0]))
            np.testing.assert_array_equal(buffer.buf_other[0][0][4, 1:3], [0., 0.])


if __name__ == '__main__':
    unittest.main()
