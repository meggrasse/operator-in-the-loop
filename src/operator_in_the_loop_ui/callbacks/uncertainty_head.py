from __future__ import annotations

from dash import callback, Input, Output, State

from operator_in_the_loop import DMA_COMMON_NAMES

from ..state import DATA_MODEL


@callback(
    Output("head-uncertainty", "value"),
    Input("dma-select", "value"),
    State("uncertainties", "data"),
)
def populate_uncertainty_textfield(dma_id, uncertainties: list) -> float | None:
    return next(
        row["uncertainty"] for row in uncertainties if row["dma_id"] == dma_id
    )


@callback(
    Output("update-uncertainty", "disabled"),
    Output("head-uncertainty-error", "children"),
    Input("head-uncertainty", "value"),
    Input("dma-select", "value"),
    Input("uncertainties", "data"),
    Input("optimization-running", "data"),
)
def validate_uncertainty_input(
    value, dma_id, uncertainties: list, optimization_running: bool
):  
    stored = next(
        row["uncertainty"] for row in uncertainties if row["dma_id"] == dma_id
    )
    if value is None or value < 0:
        return True, "Invalid input"
    if optimization_running or value == stored:
        return True, ""
    return False, ""


@callback(
    Output("uncertainties", "data"),
    Output("decision-vars-ready", "data", allow_duplicate=True),
    Output("profile-store", "data", allow_duplicate=True),
    Output("optimize-status", "children", allow_duplicate=True),
    Output("optimize-status", "className", allow_duplicate=True),
    Input("update-uncertainty", "n_clicks"),  # allows callback to fire when save button is clicked
    State("head-uncertainty", "value"),
    State("dma-select", "value"),
    State("uncertainties", "data"),
    prevent_initial_call=True,
)
def write_uncertainty_to_store(n_clicks: int, value: float, dma_id, uncertainties: list):
    updated_uncertainties = [
        (
            {"dma_id": row["dma_id"], "uncertainty": float(value)}
            if row["dma_id"] == dma_id
            else row
        )
        for row in uncertainties
    ]
    # Buffered results depend on uncertainties; drop the cache so Optimize recomputes.
    DATA_MODEL.decision_vars.buffered = None
    # Clearing decision-vars-ready re-enables Optimize via update_input_enablement.
    return updated_uncertainties, False, False, "", "status-ok"


@callback(
    Output("uncertainty-table", "data"),
    Input("uncertainties", "data"),
)
def populate_uncertainty_table(uncertainties: list) -> list:
    return [
        {
            "dma_id": DMA_COMMON_NAMES[row["dma_id"]],
            "uncertainty": row["uncertainty"],
        }
        for row in uncertainties
    ]
