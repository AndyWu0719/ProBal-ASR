"""Unit tests for the learning-rate schedule that is read from the run configuration."""
import importlib

import pytest

import gaptune_stage06c_protocol as sched

TOY = [{'until': 2, 'kind': 'linear', 'from': 1e-06, 'to': 2e-05},
       {'until': 10, 'kind': 'const', 'value': 2e-05},
       {'until': 12, 'kind': 'linear', 'from': 2e-05, 'to': 1e-06}]


def test_unconfigured_schedule_is_an_error():
    module = importlib.reload(sched)
    with pytest.raises(RuntimeError):
        module.lr_at(1)


def test_piecewise_values():
    sched.configure_schedule(TOY)
    assert sched.lr_at(1) == pytest.approx(1e-06)
    assert sched.lr_at(2) == pytest.approx(2e-05)
    assert all(sched.lr_at(t) == pytest.approx(2e-05) for t in range(3, 12))
    assert sched.lr_at(12) == pytest.approx(1e-06)
    assert sched.lr_at(500) == pytest.approx(1e-06)        # the last value is held


def test_linear_segment_is_a_straight_line():
    sched.configure_schedule([{'until': 5, 'kind': 'linear', 'from': 1e-05, 'to': 5e-05}])
    values = [sched.lr_at(t) for t in range(1, 6)]
    steps = [b - a for a, b in zip(values, values[1:])]
    assert steps == pytest.approx([1e-05] * 4)


@pytest.mark.parametrize('bad', [
    [], None, 'x', [{'until': 3, 'kind': 'const'}],
    [{'until': 3, 'kind': 'const', 'value': 1e-05}, {'until': 3, 'kind': 'const', 'value': 1e-05}],
    [{'until': 1, 'kind': 'linear', 'from': 1e-05, 'to': 2e-05}],
    [{'until': 3, 'kind': 'ramp', 'value': 1e-05}],
    [{'until': 3, 'kind': 'const', 'value': 0.0}],
    [{'until': 3, 'kind': 'const', 'value': float('nan')}],
    [{'until': 3.0, 'kind': 'const', 'value': 1e-05}],
])
def test_invalid_schedules_are_rejected(bad):
    with pytest.raises(ValueError):
        sched.parse_schedule(bad)


def test_non_positive_update_is_rejected():
    sched.configure_schedule(TOY)
    with pytest.raises(ValueError):
        sched.lr_at(0)
