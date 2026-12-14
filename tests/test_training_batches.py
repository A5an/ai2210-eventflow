"""The short-context ablation must differ from the full model ONLY in how much history is visible."""
import numpy as np
import pytest
import torch

from eventflow import deep
from eventflow.data import N_CLASSES

CPU = torch.device("cpu")


def targets(batch, k=None):
    """(history position value, target event) pairs that enter the loss."""
    ev, cats, num, target, gap, use = batch
    pos = (num[..., deep.INPUT_SLICES["position"]][..., 0] * 250).round().long()
    return sorted(zip(pos[use].tolist(), target[use].tolist()))


@pytest.mark.parametrize("k", [1, 2, 5, 20, 80])
def test_every_context_length_trains_on_the_same_targets(histories, k):
    data = deep.Batchable(histories, deep.Scaler(histories), CPU)
    rows = torch.arange(len(histories))
    windows = deep.window_batch(data, rows, k, np.random.default_rng(1))
    assert windows[0].shape[1] == k                                   # never more than k events
    assert targets(windows) == targets(deep.full_batch(data, rows))   # same supervision


def test_window_targets_follow_their_inputs(histories):
    data = deep.Batchable(histories, deep.Scaler(histories), CPU)
    ev, _, _, target, _, use = deep.window_batch(data, torch.arange(len(histories)), 10, np.random.default_rng(1))
    same = use[:, :-1] & (ev[:, 1:] != N_CLASSES)
    assert torch.equal(target[:, :-1][same], ev[:, 1:][same])         # target t = input t+1


def test_one_target_keeps_one_per_history(histories):
    data = deep.Batchable(histories, deep.Scaler(histories), CPU)
    use = deep.full_batch(data, torch.arange(len(histories)))[-1]
    one = deep.keep_one_target(use)
    assert (one.sum(1) == 1).all() and (use | ~one).all()


def test_window_prediction_uses_the_last_k_events(histories):
    torch.manual_seed(0)
    cfg = deep.DeepConfig(d_model=16, max_context=20)
    model, scaler = deep.SeqModel(cfg, [5, 4, 6, 5, 5]), deep.Scaler(histories)
    data = deep.Batchable(histories, scaler, CPU)
    p = deep.predict_cuts(model, data, np.arange(len(histories)), np.full(len(histories), 100))
    one = model(data.ev[:, 80:100], data.cats[:, 80:100], data.num[:, 80:100])[:, -1].softmax(-1).detach().numpy()
    np.testing.assert_allclose(p, one, atol=1e-5)


def test_ties_go_to_the_smaller_model():
    from eventflow.run_deep import choose
    assert choose([(1.4354, 879), (1.4352, 1142), (1.4416, 226)]) == 0      # 0.0002 is noise: smaller model
    assert choose([(1.4354, 879), (1.4300, 1142), (1.4416, 226)]) == 1      # a real difference wins
