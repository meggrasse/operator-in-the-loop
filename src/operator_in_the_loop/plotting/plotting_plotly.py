from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import wntr

from ..infradb2.infradb2_types import SensorDataKind
from ..optimization_types import DecisionVariableCollection, ProfileKind
from .plot_theme import *
from .plotting_utils import (
    PRESSURE_ZERO_THRESHOLD,
    critical_point_dataframe,
    pressure_boxplot_dataframe,
    prv_series,
    sensor_map_dataframe,
)


def _add_trailing_timestep(times: List[dt.datetime]) -> List[dt.datetime]:
    midnight = times[0]
    return [midnight, midnight + dt.timedelta(days=1)]


def add_minimum_pressure_legend(
    fig: go.Figure, *, row: int | None = None, col: int | None = None
) -> None:
    # Empty scatter so the shared dashed threshold appears once in the legend.
    trace = go.Scatter(
        x=[None],
        y=[None],
        mode="lines",
        line={"dash": "dash", "color": ERROR_BAR_COLOR, "width": 1.5},
        name="MINIMUM PRESSURE",
        showlegend=True,
        hoverinfo="skip",
    )
    if row is not None and col is not None:
        fig.add_trace(trace, row=row, col=col)
    else:
        fig.add_trace(trace)


def plot_combined_sensor_map_plotly(
    network_gis: wntr.gis.network.WaterNetworkGIS,
    pressure_sensor_data: pd.DataFrame,
    flow_sensor_data: pd.DataFrame,
    valve_map: Dict[str, List[Any]],
    dma_id: str,
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    timesteps: List | None = None,
) -> go.Figure:
    fig = go.Figure()

    pipe_x = []
    pipe_y = []
    for pipe_name, pipe_row in network_gis.pipes.iterrows():
        if pipe_name in epanet_link_id_lookup_table.index:
            current_dma_id = epanet_link_id_lookup_table.at[pipe_row.name, "DMA ID"]
            if dma_id == current_dma_id:
                for coord in pipe_row.geometry.coords:
                    pipe_x.append(coord[0])
                    pipe_y.append(coord[1])
                # Allows for break in plotted lines in `Scattermap`.
                pipe_x.append(None)
                pipe_y.append(None)

    fig.add_trace(
        go.Scattermap(
            lon=pipe_x,
            lat=pipe_y,
            mode="lines",
            line={"width": 2, "color": PIPE_COLOR},
            hoverinfo="skip",
            name="Pipes",
            showlegend=False,
        )
    )

    junction_x = []
    junction_y = []
    for junction_name, junction_row in network_gis.junctions.iterrows():
        if junction_name in epanet_node_id_lookup_table.index:
            current_dma_id = epanet_node_id_lookup_table.at[junction_name, "DMA ID"]
            if dma_id == current_dma_id:
                for coord in junction_row.geometry.coords:
                    junction_x.append(coord[0])
                    junction_y.append(coord[1])

    fig.add_trace(
        go.Scattermap(
            lon=junction_x,
            lat=junction_y,
            mode="markers",
            marker={
                "size": 7,
                "color": JUNCTION_COLOR,
                "symbol": "circle",
            },
            hoverinfo="skip",
            name="Junction",
            showlegend=False,
        )
    )

    def plot_valves(link_names: List[str], symbol: str) -> None:
        valve_x = []
        valve_y = []
        for link_name in link_names:
            if link_name in epanet_link_id_lookup_table.index:
                current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]
                if dma_id == current_dma_id:
                    valve_row = network_gis.valves.loc[link_name]
                    start = valve_row.geometry.coords[0]
                    end = valve_row.geometry.coords[-1]
                    valve_x.append((start[0] + end[0]) / 2)
                    valve_y.append((start[1] + end[1]) / 2)
        fig.add_trace(
            go.Scattermap(
                lon=valve_x,
                lat=valve_y,
                mode="markers",
                marker={"size": 10, "color": VALVE_COLOR, "symbol": symbol},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    plot_valves(valve_map["iv_link"], "cross")
    plot_valves(valve_map["dbv_link"], "triangle")

    timestep_count = len(timesteps)
    pressure_dataframe = sensor_map_dataframe(
        sensor_data=pressure_sensor_data,
        data_kind=SensorDataKind.PRESSURE,
        dma_id=dma_id,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        timestep_count=timestep_count,
    )
    flow_dataframe = sensor_map_dataframe(
        sensor_data=flow_sensor_data,
        data_kind=SensorDataKind.FLOW,
        dma_id=dma_id,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        timestep_count=timestep_count,
    )
    size_range = SENSOR_MARKER_SIZE_MAX - SENSOR_MARKER_SIZE_MIN
    received = pressure_dataframe["received_count"].to_numpy()
    valid = pressure_dataframe["valid_count"].to_numpy()
    timesteps = pressure_dataframe["timestep_count"].to_numpy()
    size_proportion = np.where(received == 0, 1.0, valid / received)
    sizes = SENSOR_MARKER_SIZE_MIN + size_range * size_proportion
    colors = np.where(timesteps == 0, 0.0, received / timesteps)
    received_labels = np.array(
        [f"{r} / {t}" for r, t in zip(received, timesteps)]
    )
    valid_labels = np.array([f"{v} / {r}" for v, r in zip(valid, received)])
    is_fully_atmospheric = (received > 0) & (valid == 0)

    def add_pressure_sensor_trace(mask: np.ndarray, colorscale) -> None:
        rows = pressure_dataframe.loc[mask]
        fig.add_trace(
            go.Scattermap(
                lon=rows["x"],
                lat=rows["y"],
                mode="markers",
                marker={
                    "size": sizes[mask],
                    "color": colors[mask],
                    "colorscale": colorscale,
                    "cmin": 0,
                    "cmax": 1,
                    "showscale": False,
                },
                customdata=[
                    {
                        "site": site,
                        "device": str(device).upper(),
                        "kind": SensorDataKind.PRESSURE.label,
                        "received": received,
                        "valid": valid,
                    }
                    for site, device, received, valid in zip(
                        rows["site_name"],
                        rows["device_kind"],
                        received_labels[mask],
                        valid_labels[mask],
                    )
                ],
                hoverinfo="none",
                hovertemplate=None,
                name=SensorDataKind.PRESSURE.label,
                showlegend=False,
            )
        )

    add_pressure_sensor_trace(~is_fully_atmospheric, SENSOR_MAP_COLORSCALE)
    # Black scale for sensors that only record atmospheric pressure.
    add_pressure_sensor_trace(is_fully_atmospheric, [[0, "black"], [1, "black"]])

    if not flow_dataframe.empty:
        received_labels = [
            f"{int(row.received_count)} / {int(row.timestep_count)}"
            for row in flow_dataframe.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scattermap(
                lon=flow_dataframe["x"],
                lat=flow_dataframe["y"],
                mode="markers",
                marker={
                    "size": SENSOR_MARKER_SIZE_MAX,
                    "color": FLOW_SENSOR_COLOR,
                },
                customdata=[
                    {
                        "site": site,
                        "device": str(device).upper(),
                        "kind": SensorDataKind.FLOW.label,
                        "received": received,
                    }
                    for site, device, received in zip(
                        flow_dataframe["site_name"],
                        flow_dataframe["device_kind"],
                        received_labels,
                    )
                ],
                hoverinfo="none",
                hovertemplate=None,
                name=SensorDataKind.FLOW.label,
                showlegend=False,
            )
        )

    fig.update_layout(
        title=None,
        map_style="carto-darkmatter",
        map_fitbounds="locations",
        # Sensors use hoverinfo="none" for Dash tooltips; pipes/valves use "skip".
        hovermode="closest",
        autosize=True,
        showlegend=False,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        uirevision=f"sensor-map-{dma_id}",
    )
    return fig

def plot_residuals_plotly(
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    residual_sensor_data: pd.DataFrame,
    data_kind: SensorDataKind,
    timesteps: List,
    dma_id: str,
    dmas: List,
) -> go.Figure:
    data_column = data_kind.label.lower()

    timestep_labels = [timestep.strftime("%H:%M") for timestep in timesteps]

    match data_kind:
        case SensorDataKind.PRESSURE:
            filtered_node_names = epanet_node_id_lookup_table[
                epanet_node_id_lookup_table["DMA ID"] == dma_id
            ].index
            filtered_internal_ids = epanet_node_id_lookup_table.loc[
                epanet_node_id_lookup_table["EPANET Node ID"].isin(filtered_node_names)
            ]["InfoWorks Node ID"]
        case SensorDataKind.FLOW:
            filtered_link_names = epanet_link_id_lookup_table[
                epanet_link_id_lookup_table["DMA ID"] == dma_id
            ].index
            filtered_internal_ids = epanet_link_id_lookup_table.loc[
                epanet_link_id_lookup_table["EPANET Link ID"].isin(filtered_link_names)
            ]["InfoWorks Link ID"]

    filtered_residual_sensor_data = residual_sensor_data.loc[
        residual_sensor_data["site_internal_id"].isin(filtered_internal_ids)
    ]

    fig = go.Figure()

    residuals_wide = filtered_residual_sensor_data.pivot(
        columns="datetime",
        index="site_name",
        values=[data_column, "residual"],
    ).dropna(axis=1, how="all")

    residual_values = residuals_wide["residual"]
    measured_values = residuals_wide[data_column]
    z = residual_values.where(measured_values.notna()).to_numpy(dtype=float)
    text = np.where(
        (data_kind == SensorDataKind.PRESSURE)
        & (measured_values.to_numpy(dtype=float) < PRESSURE_ZERO_THRESHOLD),
        "0",
        "",
    )

    y_labels = list(residual_values.index)

    match data_kind:
        case SensorDataKind.PRESSURE:
            colorscale = PRESSURE_HEATMAP_COLORSCALE
        case SensorDataKind.FLOW:
            colorscale = FLOW_HEATMAP_COLORSCALE

    # TODO: `timestep_labels` will mismatch `z` if all the sensors in a DMA don't report on a timestep.
    fig.add_trace(
        go.Heatmap(
            z=z,
            x=timestep_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            colorscale=colorscale,
            zmid=0,
            zmin=-5,
            zmax=5,
            showscale=False,
            hoverinfo="none",
            hovertemplate=None,
            xgap=1,
            ygap=1,
        )
    )

    row_count = len(y_labels)
    fig_height = (
        row_count * HEATMAP_ROW_HEIGHT_PX
        + HEATMAP_MARGIN["t"]
        + HEATMAP_MARGIN["b"]
    )
    fig.update_layout(
        title=None,
        xaxis={
            "showgrid": False,
            "fixedrange": True,
            "automargin": False,
            "tickfont": LABEL_FONT,
        },
        yaxis={
            "autorange": "reversed",
            "showgrid": False,
            "fixedrange": True,
            "automargin": False,
            "ticklabelstandoff": 18,
            "tickfont": LABEL_FONT,
        },
        hovermode="closest",
        autosize=True,
        height=fig_height,
        margin=HEATMAP_MARGIN,
        uirevision=f"residuals-{dma_id}-{data_kind.to_str()}",
    )
    return fig


def plot_azp_bar_plotly(azp: Dict[str, float]) -> go.Figure:
    labels = []
    values = []
    for profile in ProfileKind.ORDER:
        labels.append(profile.upper())
        values.append(azp[profile])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[DEEP_PALETTE[i] for i in range(len(values))],
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            textfont=LABEL_FONT,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=None,
        xaxis={**AXIS_STYLE, "title": None},
        yaxis={
            **AXIS_STYLE,
            "title": {"text": "AZP (M)", "font": LABEL_FONT, "standoff": 12},
            "rangemode": "tozero",
        },
        hovermode=False,
        dragmode=False,
        autosize=True,
        margin=MARGIN,
        uirevision="azp-bar",
    )
    return fig


def plot_pressure_boxplot_plotly(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    decision_vars: DecisionVariableCollection,
    junction_elevations: np.ndarray,
) -> go.Figure:
    updated_pressure = pd.DataFrame(decision_vars.retuned.junction_heads).sub(
        junction_elevations, axis=0
    )
    uncertain_pressure = pd.DataFrame(decision_vars.buffered.junction_heads).sub(
        junction_elevations, axis=0
    )
    pressure_dataframe = pressure_boxplot_dataframe(
        model=model,
        dma_id=dma_id,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        simulation_results=simulation_results,
        updated_pressure=updated_pressure,
        uncertain_pressure=uncertain_pressure,
    )
    fig = go.Figure()

    def add_profile_boxes(service: bool) -> None:
        label = "SERVICE (CUSTOMER)" if service else "NON-SERVICE"
        for i, profile_kind in enumerate(ProfileKind.ORDER):
            group = pressure_dataframe[
                (pressure_dataframe["profile_kind"] == profile_kind)
                & (pressure_dataframe["service"] == service)
            ]
            values = group["value"].astype(float)
            sample_count = len(values)
            profile = profile_kind.upper()
            customdata_point = {
                "profile": profile,
                "kind": label,
                "median": float(values.median()),
                "q1": float(values.quantile(0.25)),
                "q3": float(values.quantile(0.75)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
            fig.add_trace(
                go.Box(
                    x=[profile] * sample_count,
                    y=values,
                    name=label,
                    legendgroup=label,
                    showlegend=i == 0,
                    offsetgroup=label,
                    marker_color=SERVICE_COLOR if service else NON_SERVICE_COLOR,
                    customdata=[customdata_point] * sample_count,
                    hoverinfo="none",
                    hovertemplate=None,
                )
            )

    add_profile_boxes(False)
    add_profile_boxes(True)

    fig.add_hline(y=15, line_dash="dash", line_color=NON_SERVICE_COLOR)
    fig.add_hline(y=5, line_dash="dash", line_color=SERVICE_COLOR)
    add_minimum_pressure_legend(fig)
    fig.update_layout(
        title=None,
        boxmode="group",
        legend=OVERLAY_LEGEND,
        xaxis={
            "categoryorder": "array",
            "categoryarray": [kind.upper() for kind in ProfileKind.ORDER],
            **AXIS_STYLE,
        },
        yaxis={
            "title": {"text": "PRESSURE (M)", "font": LABEL_FONT},
            "range": [0, 100],
            **AXIS_STYLE,
        },
        hovermode="closest",
        autosize=True,
        margin=MARGIN,
    )
    return fig


def plot_critical_point_plotly(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    pressure_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    updated_pressure: pd.DataFrame,
    uncertain_pressure: pd.DataFrame,
    timesteps: List,
    head_uncertainty: float = 0.0,
) -> go.Figure:
    pressure_dataframe = critical_point_dataframe(
        model=model,
        dma_id=dma_id,
        pressure_data=pressure_data,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        simulation_results=simulation_results,
        updated_pressure=updated_pressure,
        uncertain_pressure=uncertain_pressure,
        head_uncertainty=head_uncertainty,
    )
    site_name = pressure_dataframe["site_name"].unique().item()
    uncertainty = float(pressure_dataframe["uncertainty"].unique().item())
    # Arbitrary date so time-of-day values render on a date axis.
    times = [dt.datetime.combine(dt.date(2000, 1, 1), t) for t in timesteps]

    fig = make_subplots(
        rows=len(ProfileKind.ORDER),
        cols=1,
        shared_xaxes=True,
    )
    for row, profile_kind in enumerate(ProfileKind.ORDER, start=1):
        dataframe = pressure_dataframe[
            pressure_dataframe["profile_kind"] == profile_kind
        ]
        color = DEEP_PALETTE[ProfileKind.ORDER.index(profile_kind)]
        pressures = dataframe["value"]
        trace = {
            "x": times,
            "y": pressures,
            "mode": "markers",
            "marker": {"color": color, "size": 5},
            "name": profile_kind.upper(),
            "legendgroup": profile_kind,
            "showlegend": True,
            "customdata": [
                {
                    "time": t.strftime("%H:%M"),
                    "pressure": float(v),
                    "profile": profile_kind.upper(),
                    "uncertainty": float(uncertainty),
                }
                for t, v in zip(times, pressures)
            ],
            "hoverinfo": "none",
            "hovertemplate": None,
        }
        if uncertainty > 0:
            trace["error_y"] = {
                "type": "constant",
                "value": uncertainty,
                "color": ERROR_BAR_COLOR,
                "thickness": 1,
                "width": 0,
            }
        fig.add_trace(go.Scatter(**trace), row=row, col=1)
        fig.add_hline(
            y=15, line_dash="dash", line_color=ERROR_BAR_COLOR, row=row, col=1
        )
    add_minimum_pressure_legend(fig, row=1, col=1)
    fig.update_xaxes(
        tickformat="%H:%M",
        dtick=60 * 60 * 1000, # 1 hour
        range=_add_trailing_timestep(times),
        **AXIS_STYLE,
    )
    fig.update_yaxes(range=[0, 100], **AXIS_STYLE)
    fig.update_yaxes(
        title={"text": "PRESSURE (M)", "font": LABEL_FONT},
        row=2,
        col=1,
    )
    fig.update_layout(
        title=None,
        showlegend=True,
        hovermode="closest",
        autosize=True,
        margin=MARGIN,
        uirevision=f"critical-point-{dma_id}-{site_name}",
    )
    # Apply after template so subplot defaults don't drop the boxed legend.
    fig.update_layout(legend=OVERLAY_LEGEND)
    return fig


def plot_time_based_flow_modulation_plotly(
    model: wntr.network.WaterNetworkModel,
    flows: pd.DataFrame,
    junction_heads: pd.DataFrame,
    junction_elevations: pd.Series,
    A12,
    valve_model_map: dict,
    epanet_link_id_lookup_table: pd.DataFrame,
    flow_data: pd.DataFrame,
    timesteps: List,
) -> go.Figure:
    series = prv_series(
        model=model,
        flows=flows,
        junction_heads=junction_heads,
        junction_elevations=junction_elevations,
        A12=A12,
        valve_model_map=valve_model_map,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        flow_data=flow_data,
    )
    # Arbitrary date so time-of-day values render on a date axis.
    times = [dt.datetime.combine(dt.date(2000, 1, 1), t) for t in timesteps]
    column_count = 2
    row_count = math.ceil(len(series) / column_count)

    fig = make_subplots(
        rows=row_count,
        cols=column_count,
        specs=[[{"secondary_y": True}] * column_count for _ in range(row_count)],
        subplot_titles=[site_name.upper() for site_name, _, _ in series],
    )
    for i, (site_name, prv_flows, outlet_pressure) in enumerate(series):
        row = i // column_count + 1
        col = i % column_count + 1
        # convert to l/s
        flows = prv_flows * 1000.0
        time_labels = [t.strftime("%H:%M") for t in times]
        customdata = [
            {
                "site": site_name,
                "time": time_label,
                "pressure": float(pressure),
                "flow": float(flow),
            }
            for time_label, pressure, flow in zip(
                time_labels, outlet_pressure, flows
            )
        ]
        fig.add_trace(
            go.Scatter(
                x=times,
                y=outlet_pressure,
                mode="lines",
                line={"color": DEEP_PALETTE[0]},
                name="OUTLET PRESSURE (M)",
                legendgroup="pressure",
                showlegend=(i == 0),
                customdata=customdata,
                hoverinfo="none",
                hovertemplate=None,
            ),
            row=row,
            col=col,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=flows,
                mode="markers",
                marker={"color": FLOW_COLOR, "size": 4},
                name="FLOW (L/S)",
                legendgroup="flow",
                showlegend=i == 0,
                customdata=customdata,
                hoverinfo="none",
                hovertemplate=None,
            ),
            row=row,
            col=col,
            secondary_y=True,
        )
    fig.update_xaxes(
        title=None,
        tickformat="%H:%M",
        dtick=6 * 60 * 60 * 1000, # 6 hours
        range=_add_trailing_timestep(times),
        **AXIS_STYLE,
    )
    fig.update_yaxes(
        title={"text": "OUTLET PRESSURE (M)", "font": LABEL_FONT},
        **AXIS_STYLE,
        secondary_y=False,
    )
    fig.update_yaxes(
        title={"text": "FLOW (L/S)", "font": LABEL_FONT},
        **AXIS_STYLE,
        secondary_y=True,
    )
    fig.update_annotations(font=SUBTITLE_FONT, xanchor="center")
    fig.update_layout(
        title=None,
        hovermode="closest",
        autosize=True,
        legend=BOTTOM_LEGEND,
        margin=MARGIN,
    )
    return fig


def plot_flow_modulation_plotly(
    model: wntr.network.WaterNetworkModel,
    flows: pd.DataFrame,
    junction_heads: pd.DataFrame,
    junction_elevations: pd.Series,
    A12,
    valve_model_map: dict,
    epanet_link_id_lookup_table: pd.DataFrame,
    flow_data: pd.DataFrame,
) -> go.Figure:
    series = prv_series(
        model=model,
        flows=flows,
        junction_heads=junction_heads,
        junction_elevations=junction_elevations,
        A12=A12,
        valve_model_map=valve_model_map,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        flow_data=flow_data,
    )
    column_count = 2
    row_count = math.ceil(len(series) / column_count)

    fig = make_subplots(
        rows=row_count,
        cols=column_count,
        subplot_titles=[site_name.upper() for site_name, _, _ in series],
    )
    for i, (site_name, prv_flows, outlet_pressure) in enumerate(series):
        row = i // column_count + 1
        col = i % column_count + 1
        # convert to l/s
        flows = prv_flows * 1000.0
        fig.add_trace(
            go.Scatter(
                x=flows,
                y=outlet_pressure,
                mode="markers",
                marker={"color": DEEP_PALETTE[0], "size": 5},
                showlegend=False,
                customdata=[
                    {
                        "site": site_name,
                        "flow": float(flow),
                        "pressure": float(pressure),
                    }
                    for flow, pressure in zip(flows, outlet_pressure)
                ],
                hoverinfo="none",
                hovertemplate=None,
            ),
            row=row,
            col=col,
        )
        fig.update_xaxes(
            title={"text": "FLOW (L/S)", "font": LABEL_FONT},
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title={"text": "OUTLET PRESSURE (M)", "font": LABEL_FONT},
            row=row,
            col=col,
        )
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)

    fig.update_annotations(font=SUBTITLE_FONT, xanchor="center")
    fig.update_layout(
        title=None,
        hovermode="closest",
        autosize=True,
        margin=MARGIN,
    )
    return fig