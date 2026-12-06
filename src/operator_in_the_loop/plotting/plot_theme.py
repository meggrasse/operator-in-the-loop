from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

FONT_FAMILY = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
    '"Helvetica Neue", Arial, sans-serif'
)
FONT_SIZE = 12
FONT_WEIGHT_SEMIBOLD = 600
LABEL_COLOR = "#8b949e"

# Base on Plotly's dark template.
dark_template = go.layout.Template(pio.templates["plotly_dark"])
dark_template.layout.update(
    font={"color": LABEL_COLOR, "family": FONT_FAMILY, "size": FONT_SIZE},
    # Transparent to reveal the backing card.
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    legend={"bgcolor": "rgba(0,0,0,0)"},
)
pio.templates.default = dark_template

FLOW_COLOR = "#ff7b72"  # PRV flow markers on time-based FM plots
ERROR_BAR_COLOR = LABEL_COLOR  # CP uncertainty bars + min-pressure threshold lines
LABEL_FONT = {
    "family": FONT_FAMILY,
    "size": FONT_SIZE,
    "color": LABEL_COLOR,
    "weight": FONT_WEIGHT_SEMIBOLD,
}
SUBTITLE_FONT = {
    "family": FONT_FAMILY,
    "size": 11,
    "color": LABEL_COLOR,
    "weight": FONT_WEIGHT_SEMIBOLD,
}
LEGEND = {
    "orientation": "h",
    "font": SUBTITLE_FONT,
    "bordercolor": "#30363d",
    "borderwidth": 1,
}
OVERLAY_LEGEND = {
    **LEGEND,
    "yanchor": "top",
    "y": 0.99,
    "xanchor": "right",
    "x": 0.99,
    "bgcolor": "rgba(22, 27, 34, 0.9)",
}
BOTTOM_LEGEND = {
    **LEGEND,
    "y": -0.12,
    "x": 0.5,
    "xanchor": "center",
    "bgcolor": "rgba(0,0,0,0)",
}
AXIS_STYLE = {
    "fixedrange": True,
    "showgrid": False,
    "showline": True,
    "linecolor": "#484f58",
    "ticks": "outside",
    "tickfont": LABEL_FONT,
    "title_font": LABEL_FONT,
}

# Based on palette's from `seaborn`.
# TODO: Explore using a color palette dependency
# rather than magic values.
DEEP_PALETTE = [
    "#4c72b0",
    "#dd8452",
    "#55a868",
    "#c44e52",
    "#8172b3",
    "#937860",
    "#da8bc3",
    "#8c8c8c",
    "#ccb974",
    "#64b5cd",
]
SENSOR_MAP_PALETTE = [
    "#a50026",
    "#d62f27",
    "#f46d43",
    "#fdad60",
    "#fee08b",
    "#feffbe",
    "#d9ef8b",
    "#a5d86a",
    "#66bd63",
    "#199750",
    "#006837",
]
PRESSURE_HEATMAP_PALETTE = [
    "#6e90bf",
    "#aab8d0",
    "#e4e5eb",
    "#f2dfdd",
    "#d9a6a4",
    "#c26f6d",
]
FLOW_HEATMAP_PALETTE = [
    "#4b8264",
    "#8caf9b",
    "#cddcd4",
    "#e3d2e6",
    "#c694ce",
    "#a956b7",
]

NON_SERVICE_COLOR = DEEP_PALETTE[3]
SERVICE_COLOR = DEEP_PALETTE[4]
FLOW_SENSOR_COLOR = DEEP_PALETTE[4]
PIPE_COLOR = DEEP_PALETTE[5]
JUNCTION_COLOR = "#9ca3af"
VALVE_COLOR = "#c9d1d9"

SENSOR_MARKER_SIZE_MIN = 8.0
SENSOR_MARKER_SIZE_MAX = 18.0


def plotly_colorscale(palette: list[str]) -> list[list[float | str]]:
    n = len(palette)
    if n == 1:
        return [[0.0, palette[0]], [1.0, palette[0]]]
    return [[i / (n - 1), color] for i, color in enumerate(palette)]

SENSOR_MAP_COLORSCALE = plotly_colorscale(SENSOR_MAP_PALETTE)
PRESSURE_HEATMAP_COLORSCALE = plotly_colorscale(PRESSURE_HEATMAP_PALETTE)
FLOW_HEATMAP_COLORSCALE = plotly_colorscale(FLOW_HEATMAP_PALETTE)

# This is key for Plotly setting the height of heatmap figures, which we then
# use to size the entire `hstack`.
HEATMAP_ROW_HEIGHT_PX = 28

MARGIN = {"l": 60, "r": 20, "t": 20, "b": 40}
# Larger left margin for long site labels.
HEATMAP_MARGIN = {**MARGIN, "l": 180}
