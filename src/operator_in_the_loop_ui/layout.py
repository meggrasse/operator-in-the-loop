"""Dash layout for residual → control → verification."""

from __future__ import annotations

import pandas as pd
from dash import dash_table, dcc, html

from operator_in_the_loop import DMA_COMMON_NAMES, ProfileKind

from .state import DATA_MODEL
from .status_messages import (
    CONTROL_DECISION_HIDDEN_STATUS_MESSAGE,
    FINAL_VERIFICATION_STATUS_MESSAGE,
)

DMA_IDS = list(DATA_MODEL.data_sources.dmas)
DMA_DROPDOWN_OPTIONS = [
    {"label": DMA_COMMON_NAMES[dma_id], "value": dma_id} for dma_id in DMA_IDS
]
CHART_GRAPH_CONFIG = {
    "displayModeBar": False,
    "responsive": False,
}
HEATMAP_GRAPH_CONFIG = {
    "displayModeBar": False,
    "staticPlot": False,
    "responsive": False,
}
SENSOR_MAP_GRAPH_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": True,
    "responsive": True,
}
TOOLTIP_CONFIG = {
    "direction": "right",
    "loading_text": "",
    "show": False,
}


def _sample_period_label() -> str:
    pressure = pd.to_datetime(DATA_MODEL.data_sources.pressure_data["datetime"])
    flow = pd.to_datetime(DATA_MODEL.data_sources.flow_data["datetime"])
    assert (
        pressure.min().date() == flow.min().date()
        and pressure.max().date() == flow.max().date()
    ), "pressure/flow sample days differ"
    if pressure.min().date() == pressure.max().date():
        return pressure.min().date().strftime("%-d %B %Y")
    return (
        f"{pressure.min().date().strftime('%d %B %Y')} - "
        f"{pressure.max().date().strftime('%d %B %Y')}"
    )


def default_uncertainties() -> list[dict]:
    by_dma = DATA_MODEL.dma_uncertainties or {dma: 0.0 for dma in DMA_IDS}
    return [
        {"dma_id": dma, "uncertainty": float(by_dma.get(dma, 0.0))}
        for dma in DMA_IDS
    ]


def build_layout() -> html.Div:
    return html.Div(
        className="app",
        children=[
            html.Header(
                className="card card-header app-header",
                children=[
                    html.H2("Operator in the Loop Dashboard"),
                    html.Span(_sample_period_label()),
                ],
            ),
            html.Div(
                className="card",
                children=[
                    html.H2("Residual Analysis"),
                    html.Div(
                        className="vstack",
                        children=[
                            html.Div(
                                className="subcard",
                                children=[
                                    html.H3("DMA Detail"),
                                    html.Div(
                                        className="hstack",
                                        children=[
                                            html.Div(
                                                className="subcard",
                                                children=[
                                                    html.H3(
                                                        "Sensor Status Map",
                                                        className="chart-title",
                                                    ),
                                                    dcc.Graph(
                                                        id="sensor-map",
                                                        className="plot sensor-map",
                                                        config=SENSOR_MAP_GRAPH_CONFIG,
                                                        responsive=True,
                                                        clear_on_unhover=True,
                                                    ),
                                                    dcc.Tooltip(
                                                        id="sensor-map-tooltip",
                                                        **TOOLTIP_CONFIG,
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                className="vstack",
                                                children=[
                                                    html.Div(
                                                        className="subcard",
                                                        children=[
                                                            html.H3(
                                                                "Pressure Residuals",
                                                                className="chart-title",
                                                            ),
                                                            dcc.Graph(
                                                                id="pressure-residual-heatmap",
                                                                className="plot heatmap",
                                                                style={"height": "auto"},
                                                                config=HEATMAP_GRAPH_CONFIG,
                                                                clear_on_unhover=True,
                                                            ),
                                                            dcc.Tooltip(
                                                                id="pressure-heatmap-tooltip",
                                                                **TOOLTIP_CONFIG,
                                                            ),
                                                        ],
                                                    ),
                                                    html.Div(
                                                        className="subcard",
                                                        children=[
                                                            html.H3(
                                                                "Flow Residuals",
                                                                className="chart-title",
                                                            ),
                                                            dcc.Graph(
                                                                id="flow-residual-heatmap",
                                                                className="plot heatmap",
                                                                style={"height": "auto"},
                                                                config=HEATMAP_GRAPH_CONFIG,
                                                                clear_on_unhover=True,
                                                            ),
                                                            dcc.Tooltip(
                                                                id="flow-heatmap-tooltip",
                                                                **TOOLTIP_CONFIG,
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="input-container",
                                        children=[
                                            html.Label("DMA", htmlFor="dma-select"),
                                            dcc.Dropdown(
                                                id="dma-select",
                                                options=DMA_DROPDOWN_OPTIONS,
                                                value=DMA_IDS[0],
                                                clearable=False,
                                                className="dropdown",
                                            ),
                                            html.Label(
                                                "Head Uncertainty (m)",
                                                htmlFor="head-uncertainty",
                                            ),
                                            dcc.Input(
                                                id="head-uncertainty",
                                                type="number",
                                                value=0.0,
                                                min=0,
                                                step=0.01,
                                            ),
                                            html.Button(
                                                "Save",
                                                id="update-uncertainty",
                                                n_clicks=0,
                                            ),
                                            html.Span(
                                                id="head-uncertainty-error",
                                                className="status-error",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="subcard",
                                children=[
                                    html.H3("Head Uncertainty"),
                                    # Rows rather than a dict so DMA IDs keep their type through JSON.
                                    dcc.Store(
                                        id="uncertainties",
                                        data=default_uncertainties(),
                                    ),
                                    dcc.Store(id="optimization-running", data=False),
                                    dash_table.DataTable(
                                        id="uncertainty-table",
                                        columns=[
                                            {"name": "DMA", "id": "dma_id"},
                                            {
                                                "name": "Head uncertainty (m)",
                                                "id": "uncertainty",
                                            },
                                        ],
                                        style_table={
                                            "width": "100%",
                                            "maxHeight": "40vh",
                                            "overflowY": "auto",
                                        },
                                        style_header={
                                            "fontWeight": 600,
                                            "backgroundColor": "#0d1117",
                                            "color": "#8b949e",
                                            "textTransform": "uppercase",
                                            "fontSize": "11px",
                                            "letterSpacing": "0.08em",
                                            "padding": "0.75rem 1rem",
                                        },
                                        style_cell={
                                            "fontFamily": "inherit",
                                            "fontSize": "14px",
                                            "padding": "0.75rem 1rem",
                                            "textAlign": "left",
                                            "backgroundColor": "#161b22",
                                            "color": "#e6edf3",
                                            "border": "1px solid #30363d",
                                        },
                                        cell_selectable=False,
                                    ),
                                    html.Div(
                                        className="input-container",
                                        children=[
                                            html.Button(
                                                "Run Optimization",
                                                id="optimize-button",
                                            ),
                                            html.Span(
                                                id="optimize-status",
                                                className="status-ok",
                                            ),
                                            dcc.Store(
                                                id="decision-vars-ready",
                                                data=False,
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                id="control-section",
                className="card",
                children=[
                    html.Div(
                        className="card-header",
                        children=[
                            html.H2("Control Decision"),
                            html.Span(
                                id="control-section-status",
                                className="status-ok card-status",
                                children=CONTROL_DECISION_HIDDEN_STATUS_MESSAGE,
                            ),
                        ],
                    ),
                    html.Div(
                        id="control-section-body",
                        hidden=True,
                        children=[
                            html.Div(
                                className="hstack",
                                children=[
                                    html.Div(
                                        className="subcard",
                                        children=[
                                            html.H3(
                                                "Average Zone Pressure",
                                                className="chart-title",
                                            ),
                                            dcc.Graph(
                                                id="azp-bar",
                                                className="plot",
                                                style={"height": "auto"},
                                                # responsive=False so Plotly keeps layout.height.
                                                config={
                                                    "displayModeBar": False,
                                                    "staticPlot": True,
                                                    "responsive": False,
                                                },
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="subcard",
                                        children=[
                                            html.H3("DMA Detail"),
                                            html.Div(
                                                className="hstack",
                                                children=[
                                                    html.Div(
                                                        className="subcard",
                                                        children=[
                                                            html.H3(
                                                                "Junction Head Distribution",
                                                                className="chart-title",
                                                            ),
                                                            dcc.Graph(
                                                                id="pressure-boxplot",
                                                                className="plot",
                                                                style={"height": "auto"},
                                                                config=CHART_GRAPH_CONFIG,
                                                                clear_on_unhover=True,
                                                            ),
                                                            dcc.Tooltip(
                                                                id="pressure-boxplot-tooltip",
                                                                **TOOLTIP_CONFIG,
                                                            ),
                                                        ],
                                                    ),
                                                    html.Div(
                                                        className="subcard",
                                                        children=[
                                                            html.H3(
                                                                id="critical-point-title",
                                                                children="Critical Point",
                                                                className="chart-title",
                                                            ),
                                                            dcc.Graph(
                                                                id="cp-plot",
                                                                className="plot",
                                                                style={"height": "auto"},
                                                                config=CHART_GRAPH_CONFIG,
                                                                clear_on_unhover=True,
                                                            ),
                                                            dcc.Tooltip(
                                                                id="critical-point-tooltip",
                                                                **TOOLTIP_CONFIG,
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                className="input-container",
                                                children=[
                                                    html.Label(
                                                        "DMA",
                                                        htmlFor="control-dma-select",
                                                    ),
                                                    dcc.Dropdown(
                                                        id="control-dma-select",
                                                        options=DMA_DROPDOWN_OPTIONS,
                                                        value=DMA_IDS[0],
                                                        clearable=False,
                                                        className="dropdown",
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="input-container",
                                children=[
                                    html.Label(
                                        "Profile decision", htmlFor="profile-decision"
                                    ),
                                    dcc.Dropdown(
                                        id="profile-decision",
                                        options=[
                                            {
                                                "label": kind.value.title(),
                                                "value": kind.value,
                                            }
                                            for kind in ProfileKind
                                        ],
                                        value=ProfileKind.IMPLEMENTED.value,
                                        clearable=False,
                                        className="dropdown",
                                    ),
                                    html.Button(
                                        "Select",
                                        id="confirm-profile",
                                    ),
                                    dcc.Store(id="profile-store", data=False),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                id="verification-section",
                className="card",
                children=[
                    html.Div(
                        className="card-header",
                        children=[
                            html.H2("Final Verification"),
                            html.Span(
                                id="verification-section-status",
                                className="status-ok card-status",
                                children=FINAL_VERIFICATION_STATUS_MESSAGE,
                            ),
                        ],
                    ),
                    html.Div(
                        id="verification-section-body",
                        hidden=True,
                        children=[
                            html.Div(
                                className="vstack",
                                children=[
                                    html.Div(
                                        className="subcard",
                                        children=[
                                            html.H3(
                                                "Time-Based Flow Modulation",
                                                className="chart-title",
                                            ),
                                            dcc.Graph(
                                                id="time-based-flow-modulation",
                                                className="plot",
                                                style={"height": "auto"},
                                                config=CHART_GRAPH_CONFIG,
                                                clear_on_unhover=True,
                                            ),
                                            dcc.Tooltip(
                                                id="time-based-flow-modulation-tooltip",
                                                **TOOLTIP_CONFIG,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="subcard",
                                        children=[
                                            html.H3(
                                                "Flow Modulation Curve",
                                                className="chart-title",
                                            ),
                                            dcc.Graph(
                                                id="flow-modulation",
                                                className="plot",
                                                style={"height": "auto"},
                                                config=CHART_GRAPH_CONFIG,
                                                clear_on_unhover=True,
                                            ),
                                            dcc.Tooltip(
                                                id="flow-modulation-tooltip",
                                                **TOOLTIP_CONFIG,
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
