"""Head-only dropout adapter for a model already initialized from verified R0.

The existing Linear module and parameter names are preserved. This module does
not create a run, authorize training, or modify the historical model source.
"""
import torch
from torch import nn


def _apply_dropout(module, inputs):
    return (module.head_dropout(inputs[0]), *inputs[1:])


def add_head_dropout(model, probability=0.1):
    if probability != 0.1:
        raise ValueError('This candidate requires dropout p=0.1')
    if not isinstance(model.head, nn.Linear) or (model.head.in_features, model.head.out_features) != (384, 8):
        raise ValueError('Expected original Linear(384,8) head')
    if hasattr(model.head, 'head_dropout'):
        raise ValueError('Dropout already installed')
    dropout = nn.Dropout(p=probability)
    # Child of head: original Classifier.train() already toggles head.train(mode).
    # A forward pre-hook applies dropout before the existing Linear without
    # changing head.weight/head.bias keys or optimizer parameter grouping.
    model.head.add_module('head_dropout', dropout)
    model.head.register_forward_pre_hook(_apply_dropout)
    dropout.train(model.head.training)
    return model


def verify_r0_head(model, r0_payload):
    expected = r0_payload['head']
    actual = model.head.state_dict()
    if set(actual) != set(expected) or not all(torch.equal(actual[k].cpu(), expected[k].cpu()) for k in expected):
        raise ValueError('R0 head was not loaded exactly')
    return True


def verify_r0(model, payload):
    """Check every backbone tensor as well as the head before any optimizer step."""
    verify_r0_head(model, payload)
    actual, expected = model.backbone.state_dict(), payload['backbone']
    if set(actual) != set(expected) or not all(torch.equal(actual[k].cpu(), expected[k].cpu()) for k in expected):
        raise ValueError('R0 backbone was not loaded exactly')
    return dict(backbone_exact=True, head_exact=True, backbone_tensors=len(actual),
                head_tensors=len(payload['head']), head_reinitialized=False)
