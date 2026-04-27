from __future__ import annotations

import logging
from datetime import datetime

from m3m_radcal.exceptions import CalibrationError

logger = logging.getLogger(__name__)


def interpolate_rho(
    rho_pre: float,
    t_pre: datetime,
    rho_post: float,
    t_post: datetime,
    t_target: datetime,
) -> float:
    """Linearly interpolate rho at t_target between pre- and post-flight values.

    Clamps t_target to [t_pre, t_post] — extrapolation is not allowed.
    Logs a warning if t_target is outside the panel-bracketed window.
    Raises CalibrationError if t_pre == t_post (zero-length window).
    """
    if t_pre >= t_post:
        raise CalibrationError(
            f"t_pre must be strictly before t_post "
            f"(got t_pre={t_pre.isoformat()}, t_post={t_post.isoformat()})"
        )

    if t_target < t_pre:
        logger.warning(
            "t_target %s is before the pre-flight panel capture %s — clamping.",
            t_target.isoformat(),
            t_pre.isoformat(),
        )
        return rho_pre

    if t_target > t_post:
        logger.warning(
            "t_target %s is after the post-flight panel capture %s — clamping.",
            t_target.isoformat(),
            t_post.isoformat(),
        )
        return rho_post

    span = (t_post - t_pre).total_seconds()
    elapsed = (t_target - t_pre).total_seconds()
    alpha = elapsed / span
    return rho_pre + (rho_post - rho_pre) * alpha
