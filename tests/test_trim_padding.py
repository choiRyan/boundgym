import os, sys
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chapter3"))
from trim_padding import trim_padding


class Fake:
    """Stands in for GRPOTrainer: 'logp' of a token is the token id, so alignment errors are visible."""
    def __init__(self):
        self.widths = []

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                           compute_entropy=False, sampling_mask=None, **kw):
        self.widths.append(input_ids.size(1))
        out = input_ids[:, -logits_to_keep:].float()
        if sampling_mask is not None:
            assert sampling_mask.size(1) == logits_to_keep
            out = out + sampling_mask[..., 0]
        return out, out * 2 if compute_entropy else None, None


def batch():
    # prompt width 3 (left-padded), completion width 5 (right-padded); row 2's completion is fully masked
    ids = torch.arange(1, 25).view(3, 8)
    mask = torch.tensor([[0, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0, 0, 0]])
    return ids, mask


@pytest.mark.parametrize("batch_size", [1, 2, None])
def test_same_values_where_mask_is_on(batch_size):
    ids, mask = batch()
    sm = torch.full((3, 5, 2), 100)
    kw = dict(batch_size=batch_size, compute_entropy=True, sampling_mask=sm, pixel_values=None, compute_aux_loss=False)
    a = Fake()._get_per_token_logps_and_entropies(None, ids, mask, 5, **kw)
    b = trim_padding(Fake())._get_per_token_logps_and_entropies(None, ids, mask, 5, **kw)
    m = mask[:, 3:]
    for x, y in zip(a[:2], b[:2]):
        assert y.shape == x.shape == (3, 5)
        assert torch.equal(x * m, y * m)


def test_rows_run_at_their_own_width():
    ids, mask = batch()
    t = trim_padding(Fake())
    t._get_per_token_logps_and_entropies(None, ids, mask, 5, batch_size=1)
    assert t.widths == [4, 8, 2]


def test_multimodal_inputs_bypass():
    ids, mask = batch()
    t = trim_padding(Fake())
    t._get_per_token_logps_and_entropies(None, ids, mask, 5, batch_size=1, pixel_values=torch.ones(1))
    assert t.widths == [8]
