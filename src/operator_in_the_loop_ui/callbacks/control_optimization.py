"""Control Decision section callbacks."""

from __future__ import annotations

from dash import callback, Input, Output
from dash.exceptions import PreventUpdate

from operator_in_the_loop.plotting.plotting_plotly import plot_azp_bar_plotly
from operator_in_the_loop.plotting.plotting_utils import CRITICAL_POINTS

from ..state import DATA_MODEL


@callback(
    Output("control-section-status", "hidden"),
    Output("control-section-body", "hidden"),
    Input("decision-vars-ready", "data"),
)
def update_control_section_visibility(ready: bool):
    if not ready:
        return False, True
    return True, False


@callback(
    Output("azp-bar", "figure"),
    Input("decision-vars-ready", "data"),
)
def update_azp_bar(ready: bool):
    if not ready:
        raise PreventUpdate
    return plot_azp_bar_plotly(DATA_MODEL.azp)


@callback(
    Output("pressure-boxplot", "figure"),
    Input("control-dma-select", "value"),
    Input("decision-vars-ready", "data"),
)
def update_pressure_boxplot(dma_id: str, ready: bool):
    if not ready:
        raise PreventUpdate
    return DATA_MODEL.pressure_boxplot_plot(dma_id=dma_id)


@callback(
    Output("cp-plot", "figure"),
    Output("critical-point-title", "children"),
    Input("control-dma-select", "value"),
    Input("decision-vars-ready", "data"),
)
def update_critical_point(dma_id: str, ready: bool):
    if not ready:
        raise PreventUpdate

    lookup_table = DATA_MODEL.data_sources.epanet_node_id_lookup_table
    pressure_data = DATA_MODEL.residual_pressure_data
    filtered_node_names = lookup_table[lookup_table["DMA ID"] == dma_id][
        "EPANET Node ID"
    ]
    filtered_internal_ids = lookup_table.loc[
        lookup_table["EPANET Node ID"].isin(filtered_node_names)
    ]["InfoWorks Node ID"]
    filtered_site_names = pressure_data.loc[
        pressure_data["site_internal_id"].isin(filtered_internal_ids)
    ]["site_name"].unique()
    site_name = next(cp for cp in CRITICAL_POINTS if cp in filtered_site_names)
    return (
        DATA_MODEL.critical_point_plot(dma_id=dma_id),
        f"Critical Point: {site_name}",
    )
