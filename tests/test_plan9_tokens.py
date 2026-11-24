import unittest
import numpy as np
import torch
from fqf_iqn_qrdqn.memory import LazyMultiStepMemory
from fqf_iqn_qrdqn.network import LSTMBase

class TokenReplayTest(unittest.TestCase):
    def test_replay_preserves_categorical_tokens_seen_during_interaction(self):
        memory = LazyMultiStepMemory(4, (4,), torch.device("cpu"), multi_step=1)
        state=np.array([10, 20, 3, 0],dtype=np.uint8)
        successor=np.array([10, 20, 3, 7],dtype=np.uint8)
        memory.append(state,7,1.,successor,False)
        batch=memory._sample([0],1)
        torch.testing.assert_close(batch[0],torch.tensor(state[None,:],dtype=torch.float32))
        torch.testing.assert_close(batch[3],torch.tensor(successor[None,:],dtype=torch.float32))
        model=LSTMBase(n_actions=40,embedding_dim=8)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(batch[0]),model(torch.tensor(state[None,:],dtype=torch.float32)))

if __name__=="__main__":unittest.main()

