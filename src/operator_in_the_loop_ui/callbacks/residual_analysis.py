from __future__ import annotations

from dash import callback, Input, Output

from operator_in_the_loop.infradb2.fetch_sensor_data import SensorDataKind

from ..state import DATA_MODEL


@callback(
    Output("sensor-map", "figure"),
    Output("pressure-residual-heatmap", "figure"),
    Output("flow-residual-heatmap", "figure"),
    Input("dma-select", "value"),
)
# Updates sensor map and heatmaps when DMA selection changes.
# Map height comes from CSS grid stretch + Graph responsive=True.
def update_residual_maps(dma_id: str):
    return (
        DATA_MODEL.sensor_map_plot(dma_id=dma_id),
        DATA_MODEL.residual_heatmap_plot(
            dma_id=dma_id,
            data_kind=SensorDataKind.PRESSURE,
        ),
        DATA_MODEL.residual_heatmap_plot(
            dma_id=dma_id,
            data_kind=SensorDataKind.FLOW,
        ),
    )
