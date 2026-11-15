import unittest
import torch
from torch import nn
from src.training.r7_head_dropout import add_head_dropout, verify_r0_head


class FakeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(384, 8)
    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.head.train(mode)
        return self
    def forward(self, x):
        return self.head(x)


class DropoutTests(unittest.TestCase):
    def test_original_weights_and_modes_are_preserved(self):
        model = FakeClassifier()
        original = {k: v.clone() for k, v in model.head.state_dict().items()}
        expected = {'head': original}
        add_head_dropout(model)
        self.assertTrue(verify_r0_head(model, expected))
        self.assertEqual(list(model.head.state_dict()), ['weight', 'bias'])
        model.train()
        self.assertTrue(model.head.head_dropout.training)
        x = torch.ones(32, 384)
        self.assertFalse(torch.equal(model(x), model(x)))
        model.eval()
        self.assertFalse(model.head.head_dropout.training)
        self.assertTrue(torch.equal(model(x), model(x)))
        self.assertTrue(verify_r0_head(model, expected))

    def test_wrong_head_or_changed_weights_are_rejected(self):
        model = FakeClassifier()
        expected = {'head': {k: v.clone() for k, v in model.head.state_dict().items()}}
        add_head_dropout(model)
        with torch.no_grad(): model.head.bias.add_(1)
        with self.assertRaises(ValueError): verify_r0_head(model, expected)
        with self.assertRaises(ValueError): add_head_dropout(model)


if __name__ == '__main__': unittest.main()
