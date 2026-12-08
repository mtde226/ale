"""pytest suite for ale.uncertainty: output-error correlation and distance to the training data."""

import json

import numpy as np
import pytest

from ale.uncertainty import (
    OutputCorrelation, TrainingDistance, compare_correlations, correlation_estimate, nearest_correlation,
)

R_TRUE = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])


def correlated_errors(n, R=R_TRUE, seed=0, rows_per_run=1, run_share=0.0):
    """
    Errors e = s * z with z ~ N(0, R) and point-dependent stds s. With
    run_share > 0, rows of the same run share part of their z (as along a
    track), so runs rather than rows are the independent units.
    """
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(R)
    n_runs = n // rows_per_run
    shared = rng.standard_normal((n_runs, R.shape[0])) @ L.T
    own = rng.standard_normal((n, R.shape[0])) @ L.T
    z = np.sqrt(run_share) * np.repeat(shared, rows_per_run, axis=0) + np.sqrt(1 - run_share) * own
    s = np.exp(rng.normal(0, 0.5, (n, R.shape[0])))  # stds vary from point to point
    groups = np.repeat(np.arange(n_runs), rows_per_run)
    return z * s, s, groups


class TestCorrelationEstimate:
    def test_recovers_correlation_with_varying_stds(self):
        e, s, g = correlated_errors(20_000)
        c = OutputCorrelation.fit(e, s, g)
        np.testing.assert_allclose(c.raw, R_TRUE, atol=0.03)
        assert c.shrinkage < 0.05 and c.n_runs == 20_000
        np.testing.assert_allclose(np.diag(c.matrix), 1)

    def test_per_output_scale_cancels(self):
        # a calibration multiplies each output's std by a constant: R must not change
        e, s, g = correlated_errors(2000)
        a = OutputCorrelation.fit(e, s, g)
        b = OutputCorrelation.fit(e, s * np.array([0.5, 2.0, 7.0]), g)
        np.testing.assert_allclose(a.raw, b.raw)
        np.testing.assert_allclose(a.matrix, b.matrix)

    def test_runs_are_the_independent_units(self):
        # 10 runs of 200 strongly shared rows: 2000 rows, but only ~10 independent units
        e, s, g = correlated_errors(2000, rows_per_run=200, run_share=0.95, seed=1)
        clustered = OutputCorrelation.fit(e, s, g)
        as_rows = OutputCorrelation.fit(e, s, np.arange(2000))  # pretending every row is independent
        assert clustered.n_runs == 10
        assert np.all(clustered.standard_error[np.triu_indices(3, 1)] > 2 * as_rows.standard_error[np.triu_indices(3, 1)])
        assert clustered.shrinkage > as_rows.shrinkage

    def test_shrinkage_formula(self):
        e, s, g = correlated_errors(300, seed=2)
        c = OutputCorrelation.fit(e, s, g)
        upper = np.triu_indices(3, 1)
        expected = np.clip(np.sum(c.standard_error[upper] ** 2) / np.sum(c.raw[upper] ** 2), 0, 1)
        assert c.shrinkage == pytest.approx(expected)
        np.testing.assert_allclose(c.matrix, (1 - c.shrinkage) * c.raw + c.shrinkage * np.eye(3))

    def test_uncorrelated_errors_shrink_to_identity(self):
        e, s, g = correlated_errors(200, R=np.eye(3), seed=3)
        assert OutputCorrelation.fit(e, s, g).shrinkage > 0.5

    def test_about_zero_keeps_shared_bias(self):
        # both outputs biased the same way: about zero they are positively correlated
        rng = np.random.default_rng(4)
        e = rng.normal(0, 0.3, (5000, 2)) + 1.0
        raw, _, _ = correlation_estimate(e, np.arange(5000))
        assert raw[0, 1] > 0.8

    def test_missing_values_pairwise(self):
        e, s, g = correlated_errors(5000, seed=5)
        e[:2500, 2] = np.nan  # output 2 is missing in half the rows
        c = OutputCorrelation.fit(e, s, g)
        np.testing.assert_allclose(c.raw, R_TRUE, atol=0.06)

    def test_single_output_and_unestimable(self):
        e, s, g = correlated_errors(100, R=np.eye(1))
        c = OutputCorrelation.fit(e, s, g)
        assert c.matrix.shape == (1, 1) and c.shrinkage == 0.0
        # one run only: nothing can be estimated, so R falls back to the identity
        c = OutputCorrelation.fit(*correlated_errors(50)[:2], np.zeros(50))
        np.testing.assert_allclose(c.matrix, np.eye(3))
        assert np.isnan(c.raw[0, 1]) and c.shrinkage == 1.0

    def test_covariance(self):
        e, s, g = correlated_errors(1000)
        c = OutputCorrelation.fit(e, s, g)
        std = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
        cov = c.covariance(std)
        assert cov.shape == (2, 3, 3)
        np.testing.assert_allclose(cov[0], np.outer(std[0], std[0]) * c.matrix)
        np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), std ** 2)

    def test_round_trip_with_nan(self):
        c = OutputCorrelation.fit(*correlated_errors(50)[:2], np.zeros(50))
        back = OutputCorrelation.from_dict(json.loads(json.dumps(c.to_dict())))
        np.testing.assert_array_equal(np.isnan(back.raw), np.isnan(c.raw))
        np.testing.assert_allclose(back.matrix, c.matrix)


class TestNearestCorrelation:
    def test_repairs_invalid_matrix(self):
        bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
        assert np.linalg.eigvalsh(bad).min() < 0
        fixed = nearest_correlation(bad)
        assert np.linalg.eigvalsh(fixed).min() > 0
        np.testing.assert_allclose(np.diag(fixed), 1)
        np.testing.assert_allclose(fixed, fixed.T)

    def test_leaves_valid_matrix(self):
        np.testing.assert_allclose(nearest_correlation(R_TRUE), R_TRUE)


class TestCompare:
    def test_same_correlation_passes(self):
        reference = OutputCorrelation.fit(*correlated_errors(3000, seed=10))
        check = compare_correlations(reference, *correlated_errors(3000, seed=11), names=["a", "b", "c"])
        assert check["max_abs_z"] < 4 and check["n_pairs_above_3"] == 0
        assert [p["outputs"] for p in check["pairs"]] == [["a", "b"], ["a", "c"], ["b", "c"]]

    def test_different_correlation_flagged(self):
        reference = OutputCorrelation.fit(*correlated_errors(3000, seed=12))
        other = np.array([[1.0, -0.5, -0.3], [-0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
        check = compare_correlations(reference, *correlated_errors(3000, R=other, seed=13), names=["a", "b", "c"])
        ab = check["pairs"][0]
        assert abs(ab["z"]) > 10 and check["n_pairs_above_3"] >= 1


class TestTrainingDistance:
    def test_distance_and_reference(self):
        rng = np.random.default_rng(0)
        train = rng.random((2000, 2))
        reference = rng.random((500, 2))
        d = TrainingDistance(train).fit_reference(reference)
        np.testing.assert_allclose(d.distance(train[:5]), 0)
        assert d.threshold == pytest.approx(np.quantile(d.distance(reference), 0.95))
        assert d.median == pytest.approx(np.median(d.distance(reference)))
        far = d.distance(np.array([[2.0, 2.0]]))[0]
        assert far == pytest.approx(np.min(np.linalg.norm(train - [2.0, 2.0], axis=1)))
        assert far > d.threshold

    def test_quantile_and_round_trip(self):
        rng = np.random.default_rng(1)
        train, reference = rng.random((500, 3)), rng.random((200, 3))
        d = TrainingDistance(train, quantile=0.5).fit_reference(reference)
        assert d.threshold == pytest.approx(d.median)
        back = TrainingDistance.from_parts(train, json.loads(json.dumps(d.to_dict())))
        assert (back.threshold, back.median, back.quantile) == (d.threshold, d.median, 0.5)

    def test_no_reference(self):
        d = TrainingDistance(np.zeros((3, 2)))
        assert d.threshold is None and d.median is None
        assert d.distance(np.empty((0, 2))).shape == (0,)
