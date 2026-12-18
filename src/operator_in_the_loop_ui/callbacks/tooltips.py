from __future__ import annotations

from dash import ClientsideFunction, clientside_callback, Input, Output, State

# Output order must match TooltipOutputModel.toDash() in tooltips.js.
# TODO: tip id vs. plot id?
def callback_args(plot_id: str, tip_id: str):
    return [
        Output(tip_id, "show"),
        Output(tip_id, "bbox"),
        Output(tip_id, "children"),
        Input(plot_id, "hoverData"),
    ]


clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "sensorMap"),
    *callback_args("sensor-map", "sensor-map-tooltip"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "pressureHeatmap"),
    *callback_args("pressure-residual-heatmap", "pressure-heatmap-tooltip"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "flowHeatmap"),
    *callback_args("flow-residual-heatmap", "flow-heatmap-tooltip"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "boxplot"),
    *callback_args("pressure-boxplot", "pressure-boxplot-tooltip"),
    State("pressure-boxplot", "figure"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "criticalPoint"),
    *callback_args("cp-plot", "critical-point-tooltip"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "timeBasedFlowMod"),
    *callback_args("time-based-flow-modulation", "time-based-flow-modulation-tooltip"),
)

clientside_callback(
    ClientsideFunction("operator_in_the_loop_tooltips", "flowModulation"),
    *callback_args("flow-modulation", "flow-modulation-tooltip"),
)
