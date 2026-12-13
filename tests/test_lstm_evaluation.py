import contextlib
import io
import types
import unittest
import numpy as np
import torch
from elegantrl_dq.agents.AgentPPO import MultiEnvDiscretePPO
from elegantrl_dq.envs.env import VecEnvironments

class ThreeStepEpisodes:
    env_num = 1

    def reset(self, evaluation=False):
        self.steps = 0
        return (self.observation(), [{'trainers_': [0], 'testers_': []}])

    def observation(self):
        return [[[np.zeros(2)]]]

    def display_characters(self, message):
        pass

    def step(self, actions, **kwargs):
        self.steps += 1
        done = self.steps % 3 == 0
        info = {'trainers_': [0], 'testers_': [], 'robots_being_killed_': [], 'reward_record_': {0: {'damage': 1.0}}}
        if done:
            info.update(win=1, fail=0, win_rate=1.0, draw_rate=0.0)
        return (self.observation(), [[1.0]], [done], [info])

class LSTMEvaluationTests(unittest.TestCase):

    def test_lstm_memory_survives_steps_and_resets_between_episodes(self):
        agent = MultiEnvDiscretePPO()
        agent.device = torch.device('cpu')
        agent.if_use_cnn = False
        agent.if_use_rnn = True
        agent.stochastic_policy_or_deterministic = False
        agent.rnn_hidden_size = 4
        agent.state_dim = 2
        agent.total_trainers_envs = [[0]]
        agent.total_testers_envs = [[]]
        agent.eval_times = 2
        agent.gamma = 0.998
        seen = []

        def predict(self, state, enemy=False):
            seen.append(float(state['rnn'][0][0, 0]))
            return (np.zeros((1, 5), dtype=int), [value + 1 for value in state['rnn']])
        agent.select_deterministic_action = types.MethodType(predict, agent)
        with contextlib.redirect_stdout(io.StringIO()):
            agent.evaluate(ThreeStepEpisodes(), if_save=False)
        self.assertEqual(seen, [0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
