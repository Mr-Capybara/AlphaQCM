import unittest
from types import SimpleNamespace
import numpy as np
import torch
from fqf_iqn_qrdqn.agent.qrqcm_agent import QRQCMAgent
from fqf_iqn_qrdqn.memory import LazyMultiStepMemory, LazyPrioritizedMultiStepMemory
from alphagen.rl.env.wrapper import AlphaEnv, OFFSET_FEATURE

class FixedNet(torch.nn.Module):
    def __init__(self, target=False, n=2):
        super().__init__()
        self.target, self.n = target, n
    def sample_noise(self): pass
    def calculate_q(self, states):
        return torch.tensor([[99., 2.], [float("nan"), float("nan")]])
    def forward(self, states):
        if self.target:
            return self.calculate_q(states)[:, None, :].expand(-1, self.n, -1)
        return torch.zeros((2, self.n, 2), requires_grad=True)

class MaskTest(unittest.TestCase):
    def agent(self):
        a = object.__new__(QRQCMAgent)
        a.env = SimpleNamespace(close=lambda:None)
        a.writer = SimpleNamespace(close=lambda:None)
        a.batch_size, a.N, a.gamma_n, a.kappa = 2, 2, 1., 1.
        a.tau_hats = torch.tensor([[.25, .75]])
        a.mask_diagnostics = {"nonterminal_targets":0, "illegal_unmasked_argmax":0}
        a.online_net, a.target_net = FixedNet(), FixedNet(True)
        a.online_mean_net, a.target_mean_net = FixedNet(n=1), FixedNet(True, n=1)
        return a

    def test_both_losses_mask_illegal_max_and_zero_terminal_nan(self):
        a = self.agent()
        states = torch.zeros((2, 3))
        actions = torch.zeros((2, 1), dtype=torch.long)
        rewards = torch.tensor([[1.], [3.]])
        dones = torch.tensor([[0.], [1.]])
        masks = torch.tensor([[False, True], [False, False]])
        for double in [False, True]:
            a.double_q_learning = double
            mse = a.calculate_mse_loss(states, actions, rewards, states, dones, None, masks)
            torch.testing.assert_close(mse, torch.tensor(9.))
            loss, _, errors = a.calculate_loss(states, actions, rewards, states, dones, None, masks)
            self.assertTrue(torch.isfinite(loss))
            torch.testing.assert_close(errors, torch.full((2, 1), 6.))
        self.assertEqual(a.mask_diagnostics["illegal_unmasked_argmax"], 4)

    def test_nonterminal_all_masked_fails(self):
        a = self.agent()
        with self.assertRaises(ValueError):
            a._next_actions(torch.ones((2, 2)), torch.zeros((2, 1)), torch.zeros((2, 2), dtype=torch.bool))

    def test_multistep_terminal_and_ring_masks_match_stored_successor(self):
        for cls in [LazyMultiStepMemory, LazyPrioritizedMultiStepMemory]:
            for n in [1, 3]:
                m = cls(4, (1,), torch.device("cpu"), multi_step=n)
                m.enable_action_masks(4)
                for i in range(12):
                    done = i in [3, 8, 11]
                    mask = np.zeros(4, bool)
                    if not done: mask[(i+1)%4] = True
                    m.append(np.array([i]), 0, 1., np.array([i+1]), done, next_action_mask=mask)
                    mask[:] = False
                states, actions, rewards, successors, dones, masks = m._sample(list(range(len(m))), len(m))
                for j in range(len(m)):
                    if dones[j]:
                        self.assertFalse(masks[j].any())
                    else:
                        self.assertEqual(masks[j].nonzero().item(), round(successors[j].item()*255)%4)
                if cls is LazyPrioritizedMultiStepMemory:
                    batch, weights = m.sample(3)
                    self.assertEqual(batch[-1].shape, (3, 4))
                    m.update_priority(torch.ones((3, 1)))

    def test_multistep_uses_last_successor_mask(self):
        m = LazyMultiStepMemory(5, (1,), torch.device("cpu"), gamma=.5, multi_step=3)
        m.enable_action_masks(4)
        for i in range(3):
            mask = np.eye(4, dtype=bool)[i+1]
            m.append(np.array([i]), 0, i+1., np.array([i+1]), False, next_action_mask=mask)
        batch = m._sample([0], 1)
        torch.testing.assert_close(batch[2], torch.tensor([[2.75]]))
        self.assertEqual(batch[-1][0].nonzero().item(), 3)

    def test_environment_does_not_mutate_previous_observation(self):
        env = AlphaEnv(pool=None, device=torch.device("cpu"), print_expr=False)
        state, _ = env.reset()
        saved = state.copy()
        next_state, *_ = env.step(OFFSET_FEATURE - 1)
        np.testing.assert_array_equal(state, saved)
        self.assertFalse(np.shares_memory(state, next_state))

if __name__ == "__main__":
    unittest.main()

