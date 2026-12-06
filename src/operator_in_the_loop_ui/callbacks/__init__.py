"""Register all Dash callbacks (import side effects; requires app already created)."""

from . import (
    control_optimization,
    final_verification,
    residual_analysis,
    run_optimization,
    tooltips,
    uncertainty_head,
)

__all__ = [
    "control_optimization",
    "final_verification",
    "residual_analysis",
    "run_optimization",
    "tooltips",
    "uncertainty_head",
]
