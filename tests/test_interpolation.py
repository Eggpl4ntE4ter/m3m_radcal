from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from m3m_radcal.exceptions import CalibrationError
from m3m_radcal.interpolation import interpolate_rho

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_T0 = datetime(2025, 6, 11, 22, 0, 0, tzinfo=UTC)
_T1 = _T0 + timedelta(hours=1)

_RHO_PRE = 1.20
_RHO_POST = 1.10


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInterpolateRho:
    def test_at_t_pre_returns_rho_pre(self) -> None:
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, _T0)
        assert result == pytest.approx(_RHO_PRE)

    def test_at_t_post_returns_rho_post(self) -> None:
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, _T1)
        assert result == pytest.approx(_RHO_POST)

    def test_midpoint(self) -> None:
        t_mid = _T0 + timedelta(minutes=30)
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_mid)
        assert result == pytest.approx((_RHO_PRE + _RHO_POST) / 2)

    def test_quarter_point(self) -> None:
        t_quarter = _T0 + timedelta(minutes=15)
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_quarter)
        expected = _RHO_PRE + 0.25 * (_RHO_POST - _RHO_PRE)
        assert result == pytest.approx(expected)

    def test_monotonic_decreasing(self) -> None:
        """rho_pre > rho_post: values should decrease as t increases."""
        t_early = _T0 + timedelta(minutes=15)
        t_late = _T0 + timedelta(minutes=45)
        r_early = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_early)
        r_late = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_late)
        assert r_early > r_late

    def test_monotonic_increasing(self) -> None:
        """rho_pre < rho_post: values should increase as t increases."""
        t_early = _T0 + timedelta(minutes=15)
        t_late = _T0 + timedelta(minutes=45)
        r_early = interpolate_rho(1.0, _T0, 1.5, _T1, t_early)
        r_late = interpolate_rho(1.0, _T0, 1.5, _T1, t_late)
        assert r_early < r_late

    def test_equal_rho_returns_constant(self) -> None:
        t_mid = _T0 + timedelta(minutes=30)
        result = interpolate_rho(1.2, _T0, 1.2, _T1, t_mid)
        assert result == pytest.approx(1.2)

    def test_before_window_clamped_to_rho_pre(self) -> None:
        t_before = _T0 - timedelta(minutes=10)
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_before)
        assert result == pytest.approx(_RHO_PRE)

    def test_after_window_clamped_to_rho_post(self) -> None:
        t_after = _T1 + timedelta(minutes=10)
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_after)
        assert result == pytest.approx(_RHO_POST)

    def test_before_window_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging
        t_before = _T0 - timedelta(minutes=10)
        with caplog.at_level(logging.WARNING, logger="m3m_radcal.interpolation"):
            interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_before)
        assert "before" in caplog.text.lower()

    def test_after_window_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging
        t_after = _T1 + timedelta(minutes=10)
        with caplog.at_level(logging.WARNING, logger="m3m_radcal.interpolation"):
            interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_after)
        assert "after" in caplog.text.lower()

    def test_within_window_no_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging
        t_mid = _T0 + timedelta(minutes=30)
        with caplog.at_level(logging.WARNING, logger="m3m_radcal.interpolation"):
            interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_mid)
        assert caplog.text == ""

    def test_equal_times_raises(self) -> None:
        with pytest.raises(CalibrationError, match="t_pre must be strictly before"):
            interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T0, _T0)

    def test_reversed_times_raises(self) -> None:
        with pytest.raises(CalibrationError):
            interpolate_rho(_RHO_PRE, _T1, _RHO_POST, _T0, _T0)

    def test_returns_float(self) -> None:
        t_mid = _T0 + timedelta(minutes=30)
        result = interpolate_rho(_RHO_PRE, _T0, _RHO_POST, _T1, t_mid)
        assert isinstance(result, float)

    def test_long_flight_precision(self) -> None:
        """Three-hour window with microsecond-precision timestamps."""
        t_post = _T0 + timedelta(hours=3)
        t_target = _T0 + timedelta(hours=1, minutes=30)
        result = interpolate_rho(1.20, _T0, 1.10, t_post, t_target)
        expected = 1.20 + (0.5) * (1.10 - 1.20)
        assert result == pytest.approx(expected, rel=1e-9)
