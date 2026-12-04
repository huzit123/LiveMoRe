"""CPU checks for checkpoint migration and differentiable LiveMoRe computation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from models.archs import LiveMoRe
from models.archs.checkpoint import HB_TO_LIVEMORE, rename_hb_state_dict


class LiveMoReTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_checkpoint_migration_preserves_predictions(self):
        torch.manual_seed(7)
        original = LiveMoRe(use_checkpoint=False).eval()
        inverse = sorted(((v, k) for k, v in HB_TO_LIVEMORE.items()),
                         key=lambda item: len(item[0]), reverse=True)
        legacy = {}
        for key, value in original.state_dict().items():
            for prefix, old_prefix in inverse:
                if key == prefix or key.startswith(prefix + '.'):
                    key = old_prefix + key[len(prefix):]
                    break
            legacy['module.' + key] = value
        restored = LiveMoRe(use_checkpoint=False).eval()
        restored.load_state_dict({'params': legacy}, strict=True)
        inputs = (torch.rand(1, 27, 36, 52), torch.rand(1, 3, 72, 104))
        with torch.no_grad():
            for expected, actual in zip(original(*inputs), restored(*inputs)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            restored.load_state_dict({'unexpected': torch.zeros(1)}, strict=True)
        with self.assertRaises(ValueError):
            rename_hb_state_dict({'fusion.head.0': 1, 'mtaf.head.0': 2})

    def test_training_gradients_and_reference_dependence(self):
        torch.manual_seed(0)
        network = LiveMoRe(use_checkpoint=True).train()
        lq, ref = torch.rand(1, 27, 32, 48), torch.rand(1, 3, 64, 96)
        output, low = network(lq, ref)
        self.assertEqual(output.shape, (1, 3, 64, 96))
        self.assertEqual(low.shape, (1, 3, 16, 24))
        self.assertEqual(set(network.mtaf.last_aux), {'photo', 'smooth', 'offset_reg'})
        loss = output.square().mean() + low.square().mean() + .01 * sum(network.mtaf.last_aux.values())
        loss.backward()
        for name, parameter in network.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for parameter in (network.mtaf.levels[0].flow_head.weight,
                          network.rta.local_refinement.offset[-1].weight,
                          network.hdpm.map_head.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        network.eval()
        with torch.no_grad():
            normal, _ = network(lq, ref)
            changed, _ = network(lq, torch.zeros_like(ref))
        self.assertGreater((normal - changed).abs().max().item(), 0)

    def test_attention_handles_fully_invalid_reference(self):
        network = LiveMoRe(use_checkpoint=False).eval()
        attention = network.rta.swca
        target, candidates = torch.randn(1, 128, 8, 8), torch.randn(1, 384, 8, 8)
        with torch.no_grad():
            output = attention(target, candidates, torch.zeros(1, 3, 8, 8))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(output.shape, target.shape)


if __name__ == '__main__':
    unittest.main()
