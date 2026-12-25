import os, sys
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chapter3"))
from skip_dead import skip_dead_groups


def make(**kw):
    calls = []

    def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        calls.append(1)
        return (model(inputs["x"]).squeeze(-1) * inputs["advantages"]).sum()
    t = SimpleNamespace(**{"beta": 0.0, "_entropy_bonus_enabled": False, "aux_loss_enabled": False,
                           "loss_type": "dapo", "compute_loss": compute_loss, **kw})
    return skip_dead_groups(t), calls


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return [p.grad.clone() for p in model.parameters()]


def test_zero_advantage_skips_with_zero_grads():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    t, calls = make()
    g = grads(model, t.compute_loss(model, {"x": torch.randn(1, 4), "advantages": torch.zeros(1)}))
    assert not calls and t.skipped_micro_batches == 1
    assert all(torch.equal(x, torch.zeros_like(x)) for x in g)  # zeros, not None


def test_live_rows_still_run():
    model = torch.nn.Linear(4, 1)
    t, calls = make()
    g = grads(model, t.compute_loss(model, {"x": torch.randn(2, 4), "advantages": torch.tensor([0.0, 0.5])}))
    assert calls and any(x.abs().sum() > 0 for x in g)


@pytest.mark.parametrize("kw", [{"beta": 0.1}, {"_entropy_bonus_enabled": True}, {"loss_type": "vespo"}])
def test_not_installed_when_other_loss_terms_exist(kw):
    model = torch.nn.Linear(4, 1)
    t, calls = make(**kw)
    t.compute_loss(model, {"x": torch.randn(1, 4), "advantages": torch.zeros(1)})
    assert calls
