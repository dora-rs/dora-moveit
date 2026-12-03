import numpy as np
import pytest

from dora_moveit.trajectory_execution.timing import limits_from_description, time_parameterize

V = np.array([1.0, 2.0]); A = np.array([2.0, 2.0])


def test_respects_velocity_and_acceleration():
    p = time_parameterize(np.array([[0, 0], [1.0, 0.5], [1.5, 2.0]]), V, A)
    ts = np.arange(0, p.duration, 0.002)
    q = np.array([p.sample(t) for t in ts])
    v = np.diff(q, axis=0) / 0.002
    assert np.all(np.abs(v) <= V * 1.01 + 1e-6)
    acc = np.diff(v, axis=0) / 0.002
    assert np.percentile(np.abs(acc), 99, axis=0).tolist() <= (A * 1.05 + 0.5).tolist()


def test_starts_and_ends_at_rest_on_waypoints():
    w = np.array([[0, 0], [1.0, 1.0]])
    p = time_parameterize(w, V, A)
    assert np.allclose(p.sample(0), w[0]) and np.allclose(p.sample(p.duration), w[-1])
    assert np.allclose(p.sample(p.duration - 1e-4), w[-1], atol=1e-3)


def test_single_joint_triangle_duration():
    p = time_parameterize(np.array([[0.0], [0.5]]), np.array([1.0]), np.array([1.0]))
    assert p.duration == pytest.approx(2 * np.sqrt(0.5), rel=1e-3)   # not reaching full speed: triangle


def test_zero_length_path():
    p = time_parameterize(np.array([[0.3, 0.3], [0.3, 0.3]]), V, A)
    assert p.duration == 0.0 and np.allclose(p.sample(1.0), [0.3, 0.3])


def test_duplicate_waypoints():
    p = time_parameterize(np.array([[0, 0], [0, 0], [1.0, 0], [1.0, 0]]), V, A)
    assert p.duration > 0 and np.allclose(p.sample(p.duration), [1.0, 0])


def test_missing_acceleration_defaults_to_half_second(ref_desc_no_accel):
    v, a = limits_from_description(ref_desc_no_accel, 1.0, 1.0)
    assert np.allclose(a, v / 0.5)


def test_scales_applied_and_validated(ref_desc):
    v1, a1 = limits_from_description(ref_desc, 1.0, 1.0)
    v, a = limits_from_description(ref_desc, 0.5, 0.25)
    assert np.allclose(v, v1 * 0.5) and np.allclose(a, a1 * 0.25)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            limits_from_description(ref_desc, bad, 1.0)
        with pytest.raises(ValueError):
            limits_from_description(ref_desc, 1.0, bad)
