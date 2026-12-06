"""Run Optimization callback (buffered IPOPT; retuned from cache)."""

from __future__ import annotations

from dash import callback, Input, Output, State

from operator_in_the_loop import ProfileKind

from ..state import DATA_MODEL
from ..status_messages import (
    OPTIMIZATION_FAILED_MESSAGE,
    OPTIMIZATION_RUNNING_MESSAGE,
    OPTIMIZATION_SUCCESS_MESSAGE,
)


def optimization_outputs(did_succeed: bool):
    if did_succeed:
        status = OPTIMIZATION_SUCCESS_MESSAGE
        status_class = "status-ok"
    else:
        status = OPTIMIZATION_FAILED_MESSAGE
        status_class = "status-error"
    return (
        did_succeed,
        status,
        status_class,
        False,
    )


@callback(
    Output("decision-vars-ready", "data"),
    Output("optimize-status", "children"),
    Output("optimize-status", "className"),
    Output("optimization-running", "data"),
    Input("optimize-button", "n_clicks"),  # allows callback to fire when optimize button is clicked
    State("uncertainties", "data"),
    running=[
        (Output("optimize-status", "children"), OPTIMIZATION_RUNNING_MESSAGE, ""),
        (Output("optimize-status", "className"), "status-ok", "status-ok"),
        (Output("optimization-running", "data"), True, False),
    ],
    prevent_initial_call=True,
)
def run_optimization(n_clicks: int, uncertainties: list):
    dma_uncertainties = {
        row["dma_id"]: float(row["uncertainty"]) for row in uncertainties
    }

    try:
        # Prefer env-loaded caches when present; only run IPOPT for missing profiles.
        if DATA_MODEL.decision_vars.retuned is None:
            DATA_MODEL.run_optimization(ProfileKind.RETUNED)
        if DATA_MODEL.decision_vars.buffered is None:
            DATA_MODEL.run_optimization(
                ProfileKind.BUFFERED,
                dma_uncertainties=dma_uncertainties,
            )
    except Exception:
        return optimization_outputs(did_succeed=False)

    return optimization_outputs(did_succeed=True)


@callback(
    Output("head-uncertainty", "disabled"),
    Output("optimize-button", "disabled"),
    Output("dma-select", "disabled"),
    Input("optimization-running", "data"),
    Input("decision-vars-ready", "data"),
)
def update_input_enablement(optimization_running: bool, decision_vars_ready: bool):
    return (
        optimization_running,
        # Disable while running, and after success until uncertainties change.
        optimization_running or decision_vars_ready,
        optimization_running,
    )
