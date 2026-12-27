"""Tests for pure-NumPy models, calibration & conformal prediction."""

import numpy as np

from bank_regime_ai.models.calibration import IsotonicPAVACalibrator, PlattCalibrator, expected_calibration_error
from bank_regime_ai.models.conformal import SplitConformalClassifier
from bank_regime_ai.models.gbt import FastBinnedGBTClassifier
from bank_regime_ai.models.logistic import IRLSLogisticRegression
from bank_regime_ai.models.preprocessing import SignedLogRobustScaler


def test_scaler_and_irls() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] + 0.8 * X[:, 1] > 0).astype(np.int32)
    Z = SignedLogRobustScaler().fit_transform(X)
    m = IRLSLogisticRegression(l2=2.0).fit(Z, y)
    p = m.predict_proba(Z)
    assert p.shape == (200,) and np.all((p > 0) & (p < 1))
    assert np.mean((p >= 0.5) == y) > 0.85


def test_gbt_and_calibrators() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 5))
    y = ((X[:, 0] * X[:, 1] > 0.2) | (X[:, 2] > 1.0)).astype(np.int32)
    g = FastBinnedGBTClassifier(n_estimators=20, max_depth=3, min_leaf=10).fit(X[:200], y[:200])
    pc = g.predict_proba(X[200:])
    pl = PlattCalibrator().fit(pc, y[200:]).predict_proba(pc)
    pv = IsotonicPAVACalibrator().fit(pc, y[200:]).predict_proba(pc)
    assert 0.0 <= expected_calibration_error(y[200:], pl) <= 0.35
    assert np.all((pv >= 0.0) & (pv <= 1.0))


def test_mondrian_conformal_shapes() -> None:
    rng = np.random.default_rng(3)
    p = rng.uniform(0.02, 0.98, size=240)
    y = rng.binomial(1, p).astype(np.int32)
    cf = SplitConformalClassifier(alpha=0.10, mondrian=True).fit(p[:120], y[:120])
    res = cf.evaluate(p[120:], y[120:])
    assert res["target_coverage"] == 0.90
    assert res["empty_set_pct"] == 0.0
