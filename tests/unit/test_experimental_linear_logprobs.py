"""Chunked head preserves masked logprobs, first-order gradients and module hooks."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location(
    "linear_logprobs", Path(__file__).parents[2] / "molt/models/experimental_linear_logprobs.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_matches_masked_ce_and_gradients(temperature):
    torch.manual_seed(4)
    head = torch.nn.Linear(16, 67, bias=False)
    model = SimpleNamespace(lm_head=head, mtp=None, config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=67)))
    hidden = torch.randn(2, 259, 16, requires_grad=True)
    targets = torch.randint(67, (2, 259))
    mask = torch.rand(2, 259) > 0.3
    logits = head(hidden).float() / temperature
    expected = -F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").reshape_as(targets)
    entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)
    (-expected[mask].mean()).backward()
    want_hidden, want_weight = hidden.grad.clone(), head.weight.grad.clone()
    hidden.grad = head.weight.grad = None
    calls = []
    hook = head.register_forward_hook(lambda *args: calls.append(1))
    with module.chunked_lm_head(model, targets, temperature, True):
        actual = head(hidden)
    hook.remove()
    assert calls == [1] and "forward" not in head.__dict__
    torch.testing.assert_close(actual[..., 0], expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual[..., 1], entropy, atol=2e-6, rtol=2e-6)
    (-actual[..., 0][mask].mean()).backward()
    torch.testing.assert_close(hidden.grad, want_hidden, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(head.weight.grad, want_weight, atol=2e-7, rtol=2e-5)


def test_rejects_head_transforms():
    model = SimpleNamespace(lm_head=torch.nn.Linear(4, 8, bias=False), mtp=None)
    for name, value in (("logits_dtype", torch.float32), ("logit_softcapping", 20.0)):
        setattr(model.lm_head, name, value)
        with pytest.raises(ValueError, match="default logits dtype and no softcap"):
            with module.chunked_lm_head(model, torch.zeros(1, 1, dtype=torch.long), 1.0, False):
                pass
        setattr(model.lm_head, name, None)
