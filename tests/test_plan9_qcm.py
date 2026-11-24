import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch
from fqf_iqn_qrdqn.agent.qrqcm_agent import QRQCMAgent
from fqf_iqn_qrdqn.memory import LazyMultiStepMemory, LazyPrioritizedMultiStepMemory

class TargetTest(unittest.TestCase):
    def agent(self):
        a = object.__new__(QRQCMAgent)
        a.env = SimpleNamespace(close=lambda:None, pool=SimpleNamespace(state={"exprs":[]}))
        a.writer = SimpleNamespace(close=lambda:None)
        a.online_net, a.target_net = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        a.online_mean_net, a.target_mean_net = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        a.epsilon_train = SimpleNamespace(step=lambda:None)
        a.target_update_interval = 5
        a.eval_interval = 100
        a.is_update = lambda:False
        return a

    def test_sync_initial_periodic_and_not_between(self):
        a = self.agent()
        a.update_target()
        torch.testing.assert_close(a.target_mean_net.weight, a.online_mean_net.weight)
        previous = a.target_mean_net.weight.detach().clone()
        with torch.no_grad():
            a.online_mean_net.weight.add_(3.)
            a.online_net.weight.add_(2.)
        a.steps = 4
        a.train_step_interval()
        torch.testing.assert_close(a.target_mean_net.weight, previous)
        a.steps = 5
        a.train_step_interval()
        torch.testing.assert_close(a.target_mean_net.weight, a.online_mean_net.weight)
        torch.testing.assert_close(a.target_net.weight, a.online_net.weight)

if __name__ == "__main__":
    unittest.main()

