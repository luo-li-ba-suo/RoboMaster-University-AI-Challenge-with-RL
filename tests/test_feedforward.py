import unittest
import numpy as np
import torch

from elegantrl_dq.agents.net import MultiAgentActorDiscretePPO


class FeedforwardTests(unittest.TestCase):
    def test_feedforward_actor_keeps_convolution_and_receives_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        actor=MultiAgentActorDiscretePPO(32,74,np.array([3,3,3,2,2]),if_use_cnn=True,
                                        if_use_conv1D=True,state_cnn_channel=6,state_seq_len=30,
                                        if_use_rnn=False,rnn_state_size=32)
        self.assertFalse(any(k.startswith('rnn.') for k in actor.state_dict()))
        vector=torch.randn(8,74)
        radar=torch.randn(8,6,30)
        action=torch.zeros((8,5),dtype=torch.long)
        logprob,entropy=actor.get_logprob_entropy(vector,action,state_cnn=radar)
        (-logprob.mean()).backward()
        gradient=actor.conv_net[0].weight.grad
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()),0)
        self.assertTrue(bool(torch.isfinite(logprob).all()))


if __name__=='__main__':
    unittest.main()
