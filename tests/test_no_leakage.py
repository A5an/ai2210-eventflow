"""A prediction may only use events before its target. These tests change the future and check
that nothing computed for the past changes."""
import numpy as np
import pytest
import torch

from conftest import CAT_SIZES, random_history
from eventflow import deep
from eventflow.data import make_valset, split_ids
from eventflow.features import history_features


def with_new_future(s, cut):
    """Same first `cut` events, different events afterwards."""
    other = random_history(np.random.default_rng(99), len(s))
    join = lambda a, b: np.concatenate([a[:cut], b[cut:]])
    return type(s)(s.sid, join(s.events, other.events), join(s.times, other.times + s.times[cut]),
                   join(s.cats, other.cats), join(s.nums, other.nums))


def test_features_do_not_see_the_future(histories):
    for s in histories:
        cut = 100
        full = history_features(s)[:cut]
        np.testing.assert_allclose(full, history_features(with_new_future(s, cut))[:cut], rtol=1e-5)
        np.testing.assert_allclose(full, history_features(s.prefix(cut)), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cfg", [
    deep.DeepConfig(arch="gru", d_model=16, inputs=("context", "sensors", "gaps", "recency")),
    deep.DeepConfig(arch="lstm", d_model=16),
    deep.DeepConfig(arch="transformer", d_model=16, position="relative"),
    deep.DeepConfig(arch="transformer", d_model=16, position="absolute"),
])
def test_deep_models_do_not_see_the_future(histories, cfg):
    torch.manual_seed(0)
    cpu = torch.device("cpu")
    model, scaler = deep.SeqModel(cfg, CAT_SIZES), deep.Scaler(histories)
    cut = 100
    p = [deep.predict_all_positions(model, deep.Batchable(seqs, scaler, cpu))[:, cut - 1]
         for seqs in (histories, [with_new_future(s, cut) for s in histories], [s.prefix(cut) for s in histories])]
    np.testing.assert_allclose(p[0], p[1], atol=1e-5)
    np.testing.assert_allclose(p[0], p[2], atol=1e-5)
    np.testing.assert_allclose(p[0].sum(1), 1, atol=1e-5)


@pytest.mark.parametrize("max_context", [0, 20])
def test_next_event_prediction_uses_the_last_observed_event(histories, max_context, monkeypatch):
    """Guards against reading the output one step too early (then the model would be asked for the
    last observed event instead of the next one)."""
    monkeypatch.setattr(deep, "get_device", lambda: torch.device("cpu"))
    torch.manual_seed(0)
    model = deep.SeqModel(deep.DeepConfig(d_model=16, max_context=max_context), CAT_SIZES)
    scaler, cut = deep.Scaler(histories), 100
    changed = [with_new_future(s, cut - 1).prefix(cut) for s in histories]     # only the last event differs
    p = deep.predict_next(model, scaler, [s.prefix(cut) for s in histories])
    assert (np.abs(p - deep.predict_next(model, scaler, changed)).max(1) > 1e-4).all()
    full = deep.predict_cuts(model, deep.Batchable(histories, scaler, torch.device("cpu")),
                             np.arange(len(histories)), np.full(len(histories), cut))
    np.testing.assert_allclose(p, full, atol=1e-5)                              # same as validation


def test_validation_targets_come_right_after_the_prefix(histories):
    val = make_valset(histories)
    for i, c, y in zip(val.idx, val.cut, val.y):
        assert y == histories[i].events[c] and 90 <= c < len(histories[i])
    per_length = np.bincount(val.cut, val.w)[90:]
    np.testing.assert_allclose(per_length, per_length[0])      # every prefix length counts the same


def test_split_keeps_histories_on_one_side():
    ids = np.array([f"S{i}" for i in range(100)])
    tr, va = split_ids(ids)
    assert len(va) == 20 and not tr & va and tr | va == set(ids)
