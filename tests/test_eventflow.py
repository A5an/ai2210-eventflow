"""Checks on small random histories. They need no data and run in seconds.

Run:  python -m pytest tests
"""
import numpy as np
import pytest
import torch

from eventflow import deep, generation, sequence_stats as stats
from eventflow.data import N_CLASSES, NUM_COLS, History, make_validation, split_ids
from eventflow.features import GROUPS, history_features

CAT_SIZES = [5, 4, 6, 5, 5]
ALL_INPUTS = ("context", "sensors", "gaps", "recency")


def random_history(rng, n):
    nums = rng.normal(size=(n, len(NUM_COLS))).astype(np.float32)
    nums[rng.random(nums.shape) < 0.05] = np.nan
    cats = np.column_stack([rng.integers(1, size, n) for size in CAT_SIZES])
    return History("S", rng.integers(0, N_CLASSES, n), np.cumsum(rng.exponential(1, n) + 0.05), cats, nums)


@pytest.fixture
def histories():
    rng = np.random.default_rng(0)
    return [random_history(rng, n) for n in rng.integers(120, 160, 12)]


def change_future(h, cut):
    """The same first `cut` events and different events after them."""
    other = random_history(np.random.default_rng(99), len(h))
    other.times += h.times[cut]
    return History(h.id, *[np.concatenate([getattr(h, x)[:cut], getattr(other, x)[cut:]])
                           for x in ("events", "times", "cats", "nums")])


def small_model(arch="gru", **options):
    torch.manual_seed(0)
    cfg = deep.Config(arch, d_model=16, layers=2, dropout=0.1, lr=0.001, batch=4, epochs=1, **options)
    return deep.EventModel(cfg, CAT_SIZES).eval()


def outputs(model, histories, scaler):
    x = deep.Tensors(histories, scaler, model.cfg.inputs, "cpu")
    with torch.no_grad():
        return model(x.events, x.cats, x.nums)


# ------------------------------------------------------------------ nothing looks into the future

def test_features_do_not_see_the_future(histories):
    for h in histories:
        before = history_features(h, GROUPS + ["relative"])[:100]
        after = history_features(change_future(h, 100), GROUPS + ["relative"])[:100]
        np.testing.assert_allclose(before, after, rtol=1e-5)


@pytest.mark.parametrize("arch, options", [
    ("gru", dict(inputs=ALL_INPUTS)), ("lstm", {}), ("transformer", {}), ("transformer", dict(position="absolute"))])
def test_networks_do_not_see_the_future(histories, arch, options):
    model, scaler = small_model(arch, **options), deep.Scaler(histories)
    before = outputs(model, histories, scaler)[:, :100]
    after = outputs(model, [change_future(h, 100) for h in histories], scaler)[:, :100]
    np.testing.assert_allclose(before, after, atol=1e-5)
    last_changed = outputs(model, [change_future(h, 99) for h in histories], scaler)[:, 99]
    assert (before[:, 99] - last_changed).abs().max() > 1e-3       # but they do use the last observed event


# ------------------------------------------------------------------ validation and training examples

def test_validation_targets_come_right_after_the_prefix(histories):
    val = make_validation(histories)
    for i, cut, y in zip(val.history, val.cut, val.y):
        assert y == histories[i].events[cut]
    weight_per_cut = np.bincount(val.cut, val.weight)[90:]
    np.testing.assert_allclose(weight_per_cut, weight_per_cut[0])   # every prefix length counts the same


def test_no_history_is_in_both_parts():
    ids = np.array([f"S{i}" for i in range(100)])
    train, val = split_ids(ids)
    assert len(val) == 20 and not train & val and train | val == set(ids)


@pytest.mark.parametrize("k", [1, 2, 5, 20, 80])
def test_windows_have_the_same_targets_as_full_histories(histories, k):
    """A model that sees only k events must get exactly the same training targets as the full model."""
    def examples(batch):
        position = (batch.nums[..., -1] * 250).round().int()
        return sorted(zip(position[batch.use].tolist(), batch.target[batch.use].tolist()))

    full = deep.Tensors(histories, deep.Scaler(histories), ("gaps",), "cpu").batch(torch.arange(len(histories)))
    windows = deep.cut_into_windows(full, k, np.random.default_rng(1))
    assert windows.events.shape[1] == k
    assert examples(windows) == examples(full)


# ------------------------------------------------------------------ statistics of generated sequences

def test_js_divergence():
    a, b = np.array([0, 0, 1, 1]), np.array([2, 2, 3, 3])
    assert stats.js_divergence(a, a) == 0
    assert stats.js_divergence(a, b) == pytest.approx(1)
    x = np.array([[0, 1] * 15])
    assert stats.js_divergence(x, np.sort(x)) == pytest.approx(0)                                      # same events
    assert stats.js_divergence(stats.ngrams(x, 2), stats.ngrams(np.sort(x), 2)) > 0.5                  # other order


def test_chance_after_finds_a_schedule():
    """A check after every 4 other events: the chance is 1 after 4 events and 0 before."""
    np.testing.assert_allclose(stats.chance_after([np.array([7, 0, 0, 0, 0] * 6)], 7, 5), [0, 0, 0, 0, 1])


def test_classifier_only_finds_real_differences():
    rng = np.random.default_rng(0)
    bursts = [np.repeat(rng.integers(0, N_CLASSES, (200, 10)), 3, axis=1) for _ in range(2)]
    assert stats.classifier_auc(*bursts) == pytest.approx(0.5, abs=0.08)
    assert stats.classifier_auc(rng.integers(0, N_CLASSES, (200, 30)), bursts[0]) > 0.95


def test_longest_copied_piece(histories):
    copy = histories[0].events[40:70]
    half = np.r_[histories[1].events[10:22], np.full(18, 20)]      # 20 is not an event
    assert list(stats.longest_copied_piece([copy, half], histories)) == [30, 12]


def test_generator_memory_is_the_same_as_reading_again(histories):
    """Feeding the generated events one by one must give the same result as reading the whole sequence."""
    scaler, h = deep.Scaler(histories), histories[0]
    torch.manual_seed(0)
    cfg = deep.Config("gru", d_model=16, layers=2, dropout=0, lr=0, batch=1, epochs=1, inputs=("gaps",))
    model = generation.Generator(cfg, CAT_SIZES).eval()
    x = deep.Tensors([h], scaler, cfg.inputs, "cpu")
    with torch.no_grad():
        full, _ = model.hidden(x.events, None, x.nums)
        _, state = model.hidden(x.events[:, :90], None, x.nums[:, :90])
        for t in range(90, len(h)):
            step, state = model.hidden(x.events[:, t:t + 1], None, x.nums[:, t:t + 1], state)
            np.testing.assert_allclose(step[0, 0], full[0, t], atol=1e-5)
