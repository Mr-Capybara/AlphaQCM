import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch
from fqf_iqn_qrdqn.agent.qrqcm_agent import QRQCMAgent
from fqf_iqn_qrdqn.memory import LazyMultiStepMemory, LazyPrioritizedMultiStepMemory

class ReplaySnapshotTest(unittest.TestCase):
    def test_replay_owns_state_snapshots(self):
        for n in [1, 3]:
            m = LazyMultiStepMemory(5, (2,), torch.device("cpu"), multi_step=n)
            state = np.array([1, 2], np.uint8)
            for i in range(n):
                m.append(state, 0, 1., state, i == n-1)
                state[:] += 1
            state[:] = 99
            batch = m._sample([0], 1)
            torch.testing.assert_close(batch[0]*255, torch.tensor([[1., 2.]]))

if __name__ == "__main__":
    unittest.main()

