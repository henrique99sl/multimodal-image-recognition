"""Calibration maths and quality gates."""
import numpy as np

from app.evaluate import check_gates, open_set, fit_logistic, positions, threshold
from app.evidence import Calibration, Evidence, Vocabulary, logistic


def test_logistic_recovers_the_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * x[:, 0] - 1)))).astype(float)
    w = fit_logistic(x, y)
    assert abs(w[1] - 2) < 0.25 and abs(w[0] + 1) < 0.2 and abs(w[2]) < 0.15
    assert logistic(w, [5, 0]) > 0.99 > 0.01 > logistic(w, [-5, 0])


def test_threshold_reaches_the_precision_or_is_unreachable():
    p = np.linspace(0, 1, 1000)
    y = (p > 0.6).astype(float)
    none, g = np.zeros(1000, bool), np.arange(1000)
    t = threshold(p, y, 0.95, none, g, 0.05)
    assert y[p >= t].mean() >= 0.95 and t < 0.6
    assert threshold(p, np.zeros(1000), 0.95, none, g, 0.05) > 1
    assert threshold(p[:10], np.ones(10), 0.95, none[:10], g[:10], 0.05) > 1  # too few samples to trust


def test_threshold_limits_false_certainties_on_unknown_classes():
    p = np.concatenate([np.linspace(0, 1, 1000), np.linspace(0, 0.9, 100)])
    y = np.concatenate([np.ones(1000), np.zeros(100)])
    unknown, g = np.arange(1100) >= 1000, np.arange(1100)
    t = threshold(p, y, 0.95, unknown, g, 0.05)
    assert (p[unknown] >= t).mean() <= 0.05 and 0.8 < t < 0.9
    p[unknown] = 1.0  # unknown classes always look certain: the status must be unreachable
    assert threshold(p, y, 0.95, unknown, g, 0.05) > 1


def test_calibration_and_evaluation_never_share_rows():
    rows = lambda ps: {r for p in ps for r in range(p, p + 10)}  # noqa: E731
    for total in (25, 500, 3669, 5000, 5794, 8041, 25250):
        for c in range(1, 41):  # the sizes may differ: that must not make them overlap
            for e in range(1, 41):
                a, b = positions(total, c, "calibrate"), positions(total, e, "evaluate")
                assert a and b and not rows(a) & rows(b)
                assert len(set(a)) == len(a) and max(a + b) + 10 <= total
    assert positions(15, 3, "calibrate") == []  # too small to be divided


def test_gates():
    g = {"a": {"min": 0.9}, "b": {"max": 0.1}}
    assert check_gates({"a": 0.95, "b": 0.05}, g) == []
    assert len(check_gates({"a": 0.8, "b": 0.2}, g)) == 2
    assert len(check_gates({"a": None}, g)) == 2  # not measured is not passing


def test_open_set_leaves_no_trace_of_the_hidden_class():
    v = Vocabulary(["cat", "dog", "car"], np.eye(3))
    ev = Evidence([0.9, 0.4, 0.1], [{"similarity": 0.9, "labels": ["cat"]}, {"similarity": 0.5, "labels": ["dog"]}],
                  v, Calibration(), None)
    assert ev.features("dog")[4] < 0          # "cat" beats it
    hidden = open_set(ev, {"cat"})
    assert hidden.features("dog")[4] > 0      # nothing hints that the answer is something else
    assert "cat" not in hidden.vocabulary.position and set(hidden.votes) == {"dog"}
    assert len(ev.vocabulary.labels) == 3
