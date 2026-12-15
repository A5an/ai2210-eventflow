"""The generation diagnostics must give the right answer on cases where we know it."""
import numpy as np
import torch

from eventflow import generation as g
from eventflow.deep import DeepConfig, Scaler, SeqModel


def test_js_divergence_known_values():
    a, b = np.array([0, 0, 1, 1]), np.array([2, 2, 3, 3])
    assert g.js_of_ids(a, a) == 0
    assert abs(g.js_of_ids(a, b) - 1) < 1e-9            # no overlap at all = 1 bit


def test_bigrams_see_order_but_event_counts_do_not():
    x = np.array([[0, 1] * 15, [0, 1] * 15])            # 0 1 0 1 ...
    y = np.sort(x, axis=1)                              # same counts: 0 0 0 ... 1 1 1
    assert g.js_of_ids(x, y) < 1e-12
    assert g.js_of_ids(g.ngram_ids(x, 2), g.ngram_ids(y, 2)) > 0.5


def test_ngram_ids_are_unique_per_ngram():
    x = np.random.default_rng(0).integers(0, g.K, (50, g.HORIZON))
    for n in (2, 3, 8):
        ids = g.ngram_ids(x, n).ravel()
        grams = np.stack([x[:, j:x.shape[1] - n + 1 + j] for j in range(n)], -1).reshape(-1, n)
        assert len(np.unique(ids)) == len(np.unique(grams, axis=0))


def test_run_lengths_and_recurrence():
    x = np.array([[5] * 10 + [6] * 20])
    assert sorted(g.run_lengths(x)) == [10, 20]
    np.testing.assert_allclose(g.recurrence(np.full((3, g.HORIZON), 4)), 1)


def test_check_hazard_finds_a_fixed_schedule(histories):
    """If a check comes exactly every 5 events, its chance is 1 after 4 other events and 0 before."""
    prefix = histories[0].prefix(100)
    prefix.events = np.r_[np.zeros(99, int), g.CHECK]
    x = np.array([[0, 0, 0, 0, g.CHECK] * 6])
    h = g.check_hazard([prefix], [x], max_steps=8)
    np.testing.assert_allclose(h, [0, 0, 0, 0, 1, 0, 0, 0])


def test_classifier_cannot_separate_two_samples_of_the_same_process():
    rng = np.random.default_rng(0)
    draw = lambda: np.repeat(rng.integers(0, g.K, (200, 10)), 3, axis=1)      # bursts of three equal events
    assert abs(g.classifier_auc(draw(), draw()) - 0.5) < 0.08
    assert g.classifier_auc(rng.integers(0, g.K, (200, 30)), draw()) > 0.95   # no bursts: easy to spot


def test_longest_training_match_finds_a_copied_piece(histories):
    rng = np.random.default_rng(3)
    copy = histories[0].events[40:40 + g.HORIZON]                            # a full copy
    part = np.r_[histories[1].events[10:22], np.full(g.HORIZON - 12, -3)]    # only 12 copied events
    assert list(g.longest_training_match(np.stack([copy, part]), histories)) == [g.HORIZON, 12]


def test_rollout_continues_the_prefix_like_a_full_rerun(histories):
    """Feeding one event at a time must give the same result as re-reading the whole history."""
    torch.manual_seed(0)
    model = SeqModel(DeepConfig(d_model=16, inputs=("gaps",), gap_head=True), [5, 4, 6, 5, 5]).eval()
    scaler = Scaler(histories)
    prefixes = [s.prefix(90 + i) for i, s in enumerate(histories)]
    events, gaps = g.rollout(model, scaler, g.gap_pool(histories, scaler), prefixes, 1.0, seed=0)
    assert events.shape == gaps.shape == (len(prefixes), g.N_SAMPLES, g.HORIZON)
    assert events.min() >= 0 and events.max() < g.K and gaps.min() > 0

    s, ev, gp = prefixes[3], events[3, 0], gaps[3, 0]
    n = len(s) + g.HORIZON
    longer = type(s)(s.sid, np.r_[s.events, ev], np.r_[s.times, s.times[-1] + np.cumsum(gp)],
                     np.zeros((n, s.cats.shape[1]), int), np.zeros((n, s.nums.shape[1]), np.float32))
    data = g.Batchable([longer], scaler, torch.device("cpu"))
    with torch.no_grad():
        full, _ = model.hidden(data.ev, data.cats, data.num)
        _, state = model.hidden(data.ev[:, :len(s)], data.cats[:, :len(s)], data.num[:, :len(s)])
        for t in range(len(s), n):
            step, state = model.hidden(data.ev[:, t:t + 1], data.cats[:, t:t + 1], data.num[:, t:t + 1], state)
            np.testing.assert_allclose(step[0, 0], full[0, t], atol=1e-5)
