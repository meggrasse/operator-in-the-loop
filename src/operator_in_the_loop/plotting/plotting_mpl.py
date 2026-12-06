import datetime as dt
import math
from typing import Any, Dict, List

import geopandas as gpd
import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
import pandas as pd
import scipy.sparse as sp
import wntr
import matplotlib as mpl

# Dash serves plots from worker threads; macOS GUI backends crash there.
mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import seaborn.objects as so

from ..infradb2.infradb2_types import SensorDataKind, DeviceKind
from ..optimization_types import ProfileKind
from .plotting_utils import (
    PRESSURE_ZERO_THRESHOLD,
    critical_point_dataframe,
    pressure_boxplot_dataframe,
    prv_series,
    sensor_map_dataframe,
)


def plot_critical_point(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    pressure_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    updated_pressure: pd.DataFrame,
    uncertain_pressure: pd.DataFrame,
) -> (plt.Figure, float, float):
    palette = sns.color_palette()
    pressure_dataframe = critical_point_dataframe(
        model=model,
        dma_id=dma_id,
        pressure_data=pressure_data,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        simulation_results=simulation_results,
        updated_pressure=updated_pressure,
        uncertain_pressure=uncertain_pressure,
        head_uncertainty=0.0,
    )
    site_name = pressure_dataframe["site_name"].unique().item()
    residuals = pressure_data.loc[pressure_data["site_name"] == site_name]["residual"]
    yerr = abs(min(min(residuals), 0))
    max_residual = max(residuals)
    fig, axs = plt.subplots(nrows=3)

    for ax, profile_kind in zip(axs, ProfileKind.ORDER):
        profile_df = pressure_dataframe[
            pressure_dataframe["profile_kind"] == profile_kind
        ]
        scatter = sns.scatterplot(
            profile_df,
            x=profile_df.index,
            y="value",
            hue="profile_kind",
            palette=palette,
            hue_order=list(ProfileKind.ORDER),
            ax=ax,
        )
        scatter.errorbar(
            x=profile_df.index.to_numpy(),
            y=profile_df["value"].to_numpy(),
            yerr=yerr,
            fmt="none",
            ecolor="k",
        )
        ax.axhline(y=15, linestyle="--", color=palette.as_hex()[0])
        ax.set_ylim(bottom=0, top=100)
        scatter.set_xticks([])

    simulated_pressure_dataframe = pressure_dataframe[
        pressure_dataframe["profile_kind"] == ProfileKind.IMPLEMENTED
    ]
    new_pressure_df = pressure_dataframe[
        pressure_dataframe["profile_kind"] == ProfileKind.RETUNED
    ]
    simulated_pressure_resdiual_low_pressure_prop = (
        simulated_pressure_dataframe["value"].sub(max_residual) < 15
    ).sum() / 96
    retuned_pressure_resdiual_low_pressure_prop = (
        new_pressure_df["value"].sub(max_residual) < 15
    ).sum() / 96

    return (
        fig,
        simulated_pressure_resdiual_low_pressure_prop,
        retuned_pressure_resdiual_low_pressure_prop,
    )

def plot_pressure_boxplot(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    updated_pressure: pd.DataFrame,
    uncertain_pressure: pd.DataFrame,
) -> plt.Figure:
    fig = plt.figure()
    pressure_dataframe = pressure_boxplot_dataframe(
        model=model,
        dma_id=dma_id,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        simulation_results=simulation_results,
        updated_pressure=updated_pressure,
        uncertain_pressure=uncertain_pressure,
    )
    sns.boxplot(pressure_dataframe, x="profile_kind", y="value", hue="service")
    plt.axhline(y=15, linestyle="--")
    plt.axhline(y=5, linestyle="--")
    plt.ylim(top=100)
    plt.ylim(bottom=0)
    return fig

def plot(
    model: wntr.network.WaterNetworkModel,
    q: NDArray[np.float_],
    h: NDArray[np.float_],
    z: pd.Series,
    A12: sp.csr_matrix,
    valve_model_map: dict,
    epanet_link_id_lookup_table: pd.DataFrame,
    flow_data: pd.DataFrame,
) -> plt.Figure:
    series = prv_series(
        model=model,
        flows=pd.DataFrame(q),
        junction_heads=pd.DataFrame(h),
        junction_elevations=z,
        A12=A12,
        valve_model_map=valve_model_map,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        flow_data=flow_data,
    )

    column_count = 2
    row_count = math.ceil(len(series) / column_count)
    fig, axs = plt.subplots(row_count, column_count)
    for ax, (site_name, prv_flows, outlet_pressure) in zip(axs.flatten(), series):
        ax.set_title(site_name)

        sns.lineplot(data=outlet_pressure, ax=ax)

        ax2 = ax.twinx()
        sns.scatterplot(prv_flows, ax=ax2, color="red")

        ax.set(xlabel="Timestamp", ylabel="Pressure [m]")
        ax.set_xticklabels([])
        ax2.set_ylabel("Flow [m^3/s]", color="red")

    return fig

def plot_sensor_map(
    network_gis: wntr.gis.network.WaterNetworkGIS,
    sensor_data: pd.DataFrame,
    data_kind: SensorDataKind,
    valve_map: Dict[str, List[Any]],
    dma_id: str,
    dmas: List,
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    timestep_count: int,
) -> plt.Figure:
    palette = sns.color_palette("deep").as_hex()

    fig, ax = plt.subplots(figsize=(12, 9))

    for _, (_, pipe_row) in enumerate(network_gis.pipes.iterrows()):
        pipe_x = []
        pipe_y = []
        if pipe_row.name in epanet_link_id_lookup_table.index:
            current_dma_id = epanet_link_id_lookup_table.at[pipe_row.name, "DMA ID"]
            if dma_id == current_dma_id:
                for coordinates in pipe_row.geometry.coords:
                    pipe_x.append(coordinates[0])
                    pipe_y.append(coordinates[1])
                if pd.isna(dma_id):
                    color = "black"
                else:
                    palette_index = dmas.index(dma_id)
                    color = palette[palette_index]

                ax.plot(pipe_x, pipe_y, color=color, linewidth=1.5, zorder=1)
            # TODO: add legend
    for _, (_, junction_row) in enumerate(network_gis.junctions.iterrows()):
        pipe_x = []
        pipe_y = []
        if junction_row.name in epanet_node_id_lookup_table.index:
            current_dma_id = epanet_node_id_lookup_table.at[junction_row.name, "DMA ID"]
            if dma_id == current_dma_id:
                for coordinates in junction_row.geometry.coords:
                    pipe_x.append(coordinates[0])
                    pipe_y.append(coordinates[1])
                if pd.isna(dma_id):
                    color = "black"
                else:
                    palette_index = dmas.index(dma_id)
                    color = palette[palette_index]

                ax.plot(pipe_x, pipe_y, "bo")
            # TODO: add legend

    boundary_valves = pd.DataFrame(columns=["x", "y", "type"])
    for link_name in valve_map["iv_link"]:
        if link_name in epanet_link_id_lookup_table.index:
            current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]
            if dma_id == current_dma_id:
                valve_row = network_gis.valves.loc[link_name]
                boundary_valve_x_start, boundary_valve_y_start = (
                    valve_row.geometry.coords[0]
                )
                boundary_valve_x_end, boundary_valve_y_end = valve_row.geometry.coords[
                    len(valve_row.geometry.coords) - 1
                ]
                boundary_valve_x = (boundary_valve_x_start + boundary_valve_x_end) / 2
                boundary_valve_y = (boundary_valve_y_start + boundary_valve_y_end) / 2
                boundary_valves.loc[link_name, "x"] = boundary_valve_x
                boundary_valves.loc[link_name, "y"] = boundary_valve_y
                boundary_valves.loc[link_name, "type"] = "iv"
    for link_name in valve_map["dbv_link"]:
        if link_name in epanet_link_id_lookup_table.index:
            current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]
            if dma_id == current_dma_id:
                valve_row = network_gis.valves.loc[link_name]
                boundary_valve_x_start, boundary_valve_y_start = (
                    valve_row.geometry.coords[0]
                )
                boundary_valve_x_end, boundary_valve_y_end = valve_row.geometry.coords[
                    len(valve_row.geometry.coords) - 1
                ]
                boundary_valve_x = (boundary_valve_x_start + boundary_valve_x_end) / 2
                boundary_valve_y = (boundary_valve_y_start + boundary_valve_y_end) / 2
                boundary_valves.loc[link_name, "x"] = boundary_valve_x
                boundary_valves.loc[link_name, "y"] = boundary_valve_y
                boundary_valves.loc[link_name, "type"] = "dbv"

        # if it's a bit messy (i.e. not directly on the plot), could always
        # represent with a string of `x`s -- i think the DBVs can be a bit
        # long (maybe for the DBVs one at inlet and outlet -- TODO)

    (
        so.Plot(boundary_valves, x="x", y="y", marker="type")
        .add(so.Dot({"zorder": 2}, marker="X", color="k"))
        .scale(marker={"iv": "X", "dbv": "1"})
        .on(ax)
        .plot()
    )

    sensor_map_df = sensor_map_dataframe(
        sensor_data=sensor_data,
        data_kind=data_kind,
        dma_id=dma_id,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        timestep_count=timestep_count,
    )

    status_cmap = sns.color_palette("RdYlGn").as_hex()

    if sensor_map_df.empty is False:
        # workound pointsize
        if sensor_map_df["reading_count"].nunique() > 1:
            match data_kind:
                case SensorDataKind.PRESSURE:
                    (
                        so.Plot(
                            sensor_map_df,
                            x="x",
                            y="y",
                            color="reading_proportion_nonzero",
                            marker="device_kind",
                            pointsize="reading_count",
                        )
                        .add(
                            so.Dot(
                                {"zorder": 4},
                                edgecolor="k",
                                edgewidth=1.0,
                                edgealpha=1.0,
                            )
                        )
                        .scale(
                            color="RdYlGn",
                            marker={
                                DeviceKind.CLAVAL.to_str(): "D",
                                DeviceKind.INFRASENSE_TSRT.to_str(): "s",
                                DeviceKind.INFLOWSENSE_1P.to_str(): "^",
                                DeviceKind.TECHNOLOG.to_str(): "o",
                            },
                        )
                        .on(ax)
                        .plot()
                    )
                case SensorDataKind.FLOW:
                    (
                        so.Plot(
                            sensor_map_df,
                            x="x",
                            y="y",
                            marker="device_kind",
                            pointsize="reading_count",
                        )
                        .add(
                            so.Dot(
                                {"zorder": 4},
                                edgecolor="k",
                                edgewidth=1.0,
                                edgealpha=1.0,
                                color=status_cmap[len(status_cmap) - 1],
                            )
                        )
                        .scale(
                            marker={
                                DeviceKind.CLAVAL.to_str(): "D",
                                DeviceKind.INFRASENSE_TSRT.to_str(): "s",
                                DeviceKind.INFLOWSENSE_1P.to_str(): "^",
                                DeviceKind.TECHNOLOG.to_str(): "o",
                            },
                        )
                        .on(ax)
                        .plot()
                    )
        else:
            match data_kind:
                case SensorDataKind.PRESSURE:
                    (
                        so.Plot(
                            sensor_map_df,
                            x="x",
                            y="y",
                            color="reading_proportion_nonzero",
                            marker="device_kind",
                        )
                        .add(
                            so.Dot(
                                {"zorder": 4},
                                edgecolor="k",
                                edgewidth=1.0,
                                edgealpha=1.0,
                            )
                        )
                        .scale(
                            color="RdYlGn",
                            marker={
                                DeviceKind.CLAVAL.to_str(): "D",
                                DeviceKind.INFRASENSE_TSRT.to_str(): "s",
                                DeviceKind.INFLOWSENSE_1P.to_str(): "^",
                                DeviceKind.TECHNOLOG.to_str(): "o",
                            },
                        )
                        .on(ax)
                        .plot()
                    )
                case SensorDataKind.FLOW:
                    (
                        so.Plot(
                            sensor_map_df, x="x", y="y", marker="device_kind"
                        )
                        .add(
                            so.Dot(
                                {"zorder": 4},
                                edgecolor="k",
                                edgewidth=1.0,
                                edgealpha=1.0,
                                color=status_cmap[len(status_cmap) - 1],
                            )
                        )
                        .scale(
                            marker={
                                DeviceKind.CLAVAL.to_str(): "D",
                                DeviceKind.INFRASENSE_TSRT.to_str(): "s",
                                DeviceKind.INFLOWSENSE_1P.to_str(): "^",
                                DeviceKind.TECHNOLOG.to_str(): "o",
                            },
                        )
                        .on(ax)
                        .plot()
                    )

        for _, row in sensor_map_df.iterrows():
            ax.annotate(
                row["site_name"],
                (row["x"], row["y"]),
                textcoords="offset points",
                xytext=(0, -10),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="square"),
                zorder=3,
            )
            plt.axis("off")

    return fig

def plot_residuals(
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    residual_sensor_data: pd.DataFrame,
    data_kind: SensorDataKind,
    timesteps: List,
    dma_id: str,
    dmas: List,
) -> plt.Figure:
    palette = sns.color_palette("deep").as_hex()

    match data_kind:
        case SensorDataKind.PRESSURE:
            data_column = "pressure"
        case SensorDataKind.FLOW:
            data_column = "flow"

    timestep_labels = [
        timesteps[i].strftime("%H:%M") if i % 4 == 0 else ""
        for i in range(0, len(timesteps))
    ]
    cols = pd.MultiIndex.from_product([["datetime"], [data_column, "residual"]])
    residuals_wide = pd.DataFrame(columns=cols)
    match data_kind:
        case SensorDataKind.PRESSURE:
            cmap = sns.color_palette("vlag", as_cmap=True)
            filtered_node_names = epanet_node_id_lookup_table[
                epanet_node_id_lookup_table["DMA ID"] == dma_id
            ].index
            filtered_internal_ids = epanet_node_id_lookup_table.loc[
                # TODO: update "site_internal_id" column in InfraDB2 data.
                epanet_node_id_lookup_table["EPANET Node ID"].isin(filtered_node_names)
            ]["InfoWorks Node ID"]
            filtered_residual_sensor_data = residual_sensor_data.loc[
                residual_sensor_data["site_internal_id"].isin(filtered_internal_ids)
            ]
            if filtered_residual_sensor_data.empty is False:
                residuals_wide = filtered_residual_sensor_data.pivot(
                    columns="datetime",
                    index="site_name",
                    values=[data_column, "residual"],
                ).dropna(axis=1, how="all")
                annotations = np.where(
                    residuals_wide[data_column] < PRESSURE_ZERO_THRESHOLD,
                    "0",
                    "",
                )
        case SensorDataKind.FLOW:
            cmap = sns.diverging_palette(145, 300, s=60, as_cmap=True)
            filtered_link_names = epanet_link_id_lookup_table[
                epanet_link_id_lookup_table["DMA ID"] == dma_id
            ].index
            filtered_internal_ids = epanet_link_id_lookup_table.loc[
                # TODO: update "site_internal_id" column in InfraDB2 data.
                epanet_link_id_lookup_table["EPANET Link ID"].isin(filtered_link_names)
            ]["InfoWorks Link ID"]
            filtered_residual_sensor_data = residual_sensor_data.loc[
                residual_sensor_data["site_internal_id"].isin(filtered_internal_ids)
            ]
            residuals_wide = filtered_residual_sensor_data.pivot(
                columns="datetime",
                index="site_name",
                values=[data_column, "residual"],
            ).dropna(axis=1, how="all")
            if filtered_residual_sensor_data.empty is False:
                annotations = np.ndarray(
                    shape=residuals_wide[data_column].shape, dtype=str
                )
                annotations.fill("")

    cmap.set_bad()
    palette_index = dmas.index(dma_id)
    color = palette[palette_index]
    # figure = plt.figure(facecolor=color, figsize=(12, 9))
    figure, ax = plt.subplots(figsize=(18, 9))
    if filtered_residual_sensor_data.empty is False:

        plt.title(dma_id)
        sns.heatmap(
            residuals_wide["residual"],
            vmin=-5,
            vmax=5,
            cmap=cmap,
            center=0,
            annot=annotations,
            fmt="s",
            annot_kws={"c": "k"},
            # square=True,
            xticklabels=timestep_labels,
            yticklabels=residuals_wide.index,
            mask=pd.isna(residuals_wide[data_column]),
        )
    plt.yticks(rotation=0)
    ax.set_aspect('equal')
    return figure

# TODO: use `DecisionVariables``
def plot_flow_modulation_curve(
    model: wntr.network.WaterNetworkModel,
    flows: pd.DataFrame,
    junction_heads: pd.DataFrame,
    junction_elevations: pd.DataFrame,
    A12: sp.csr_matrix,
    valve_model_map: dict,
) -> plt.Figure:
    # DecisionVariables may arrive as DataFrames; use ndarray row indexing.
    flows = np.asarray(flows)
    junction_heads = np.asarray(junction_heads)
    junction_elevations = np.asarray(junction_elevations)

    prv_link_index_map = [
        model.link_name_list.index(prv_name) for prv_name in valve_model_map["prv_link"]
    ]
    column_count = 2
    row_count = math.ceil(len(prv_link_index_map) / column_count)
    fig, axs = plt.subplots(row_count, column_count)
    for i, ax in enumerate(axs.flatten()):
        ax.set_title(prv_link_index_map[i])
        link_index = prv_link_index_map[i]
        out_index = A12[link_index].indices[
            np.where(A12[link_index].data == 1)[0].item()
        ]
        prv_flows = flows[link_index]

        # TODO: move to generic function on `DecisionVariables`
        outlet_pressure = junction_heads[out_index] - junction_elevations[out_index]

        sns.scatterplot(x=prv_flows, y=outlet_pressure, ax=ax)

        # this creates different coefficients for each column (i.e. timestamp)
        polynomial = Polynomial.fit(prv_flows, outlet_pressure, 2)

        x = np.arange(min(prv_flows) * 0.99, max(prv_flows) * 1.25, 1 / 1000)
        y = polynomial(x)

        # sns.lineplot(x=x, y=y, ax=ax)

        ax.set(xlabel="Flow [m^3/s]", ylabel="Outlet Pressure [m]")
    return fig

# add source heads if time permis
def plot_pressure_distribution(
    network_gis: wntr.gis.network.WaterNetworkGIS,
    junction_heads: pd.DataFrame,
    junction_elevations: pd.DataFrame,
    source_heads: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    timestep: int,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 9))
    # really, this should be the reservoir.
    max_head = source_heads.to_numpy().max()
    palette = sns.color_palette("RdYlGn", as_cmap=True)
    palette.set_under("black")
    for _, (_, pipe_row) in enumerate(network_gis.pipes.iterrows()):
        pipe_x = []
        pipe_y = []
        if pipe_row.name in epanet_link_id_lookup_table.index:
            current_dma_id = epanet_link_id_lookup_table.at[pipe_row.name, "DMA ID"]
            if "2005" == current_dma_id:
                for coordinates in pipe_row.geometry.coords:
                    pipe_x.append(coordinates[0])
                    pipe_y.append(coordinates[1])
                # if pd.isna(dma_id):
                #     color = "black"
                # else:
                #     palette_index = dmas.index(dma_id)
                #     color = palette[palette_index]

                ax.plot(pipe_x, pipe_y, color="black", linewidth=1.5, zorder=1)
    for i, (junction_name, junction_row) in enumerate(network_gis.junctions.iterrows()):
        current_dma_id = epanet_node_id_lookup_table.at[junction_name, "DMA ID"]
        if "2005" == current_dma_id:
            node_x = []
            node_y = []
            if junction_row.name in epanet_node_id_lookup_table.index:
                for coordinates in junction_row.geometry.coords:
                    node_x.append(coordinates[0])
                    node_y.append(coordinates[1])
                normalized_head = (
                    junction_heads[i, timestep] - junction_elevations[i]
                ) / max_head

                ax.plot(
                    node_x, node_y, "o", color=palette(normalized_head), markersize=8
                )

                if junction_name == "node_2752":
                    ax.annotate(
                        "BWFL 35",  # the label text
                        (node_x[0], node_y[0]),  # anchor point
                        xytext=(5, 5),  # offset text by (dx, dy) pixels
                        textcoords="offset points",
                        fontsize=9,
                        color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6),
                    )

                if junction_name == "node_2318":
                    ax.annotate(
                        "Ridgeway Rd",  # the label text
                        (node_x[0], node_y[0]),  # anchor point
                        xytext=(5, 5),  # offset text by (dx, dy) pixels
                        textcoords="offset points",
                        fontsize=9,
                        color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6),
                    )

    # add colorbar
    norm = mpl.colors.Normalize(vmin=15, vmax=max_head)
    sm = mpl.cm.ScalarMappable(cmap=palette, norm=norm)
    sm.set_array([])  # required for matplotlib < 3.1
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8, extend="min")
    cbar.set_label("Head (m)", fontsize=12)

    plt.axis("off")
    return fig

# def plot_sensor_map(
#     network_gis: wntr.gis.network.WaterNetworkGIS,
#     sensor_data: pd.DataFrame,
#     data_kind: SensorDataKind,
#     valve_map: Dict[str, List[Any]],
#     dma_id: str,
#     dmas: List,
#     epanet_node_id_lookup_table: pd.DataFrame,
#     epanet_link_id_lookup_table: pd.DataFrame,
# ) -> plt.Figure:

#     epanet_node_id_lookup_table.set_index("EPANET Node ID", drop=False, inplace=True)
#     epanet_link_id_lookup_table.set_index("EPANET Link ID", drop=False, inplace=True)

#     palette = sns.color_palette("deep").as_hex()

#     match data_kind:
#         case SensorDataKind.PRESSURE:
#             data_column = "pressure"
#         case SensorDataKind.FLOW:
#             data_column = "flow"

#     fig, ax = plt.subplots(figsize=(12, 9))

#     boundary_valves = pd.DataFrame(columns=["x", "y", "type"])
#     for link_name in valve_map["iv_link"]:
#         if link_name in epanet_link_id_lookup_table.index:
#             current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]
#             if dma_id == current_dma_id:
#                 valve_row = network_gis.valves.loc[link_name]
#                 boundary_valve_x_start, boundary_valve_y_start = (
#                     valve_row.geometry.coords[0]
#                 )
#                 boundary_valve_x_end, boundary_valve_y_end = valve_row.geometry.coords[
#                     len(valve_row.geometry.coords) - 1
#                 ]
#                 boundary_valve_x = (boundary_valve_x_start + boundary_valve_x_end) / 2
#                 boundary_valve_y = (boundary_valve_y_start + boundary_valve_y_end) / 2
#                 boundary_valves.loc[link_name, "x"] = boundary_valve_x
#                 boundary_valves.loc[link_name, "y"] = boundary_valve_y
#                 boundary_valves.loc[link_name, "type"] = "iv"
#     for link_name in valve_map["dbv_link"]:
#         if link_name in epanet_link_id_lookup_table.index:
#             current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]
#             if dma_id == current_dma_id:
#                 valve_row = network_gis.valves.loc[link_name]
#                 boundary_valve_x_start, boundary_valve_y_start = (
#                     valve_row.geometry.coords[0]
#                 )
#                 boundary_valve_x_end, boundary_valve_y_end = valve_row.geometry.coords[
#                     len(valve_row.geometry.coords) - 1
#                 ]
#                 boundary_valve_x = (boundary_valve_x_start + boundary_valve_x_end) / 2
#                 boundary_valve_y = (boundary_valve_y_start + boundary_valve_y_end) / 2
#                 boundary_valves.loc[link_name, "x"] = boundary_valve_x
#                 boundary_valves.loc[link_name, "y"] = boundary_valve_y
#                 boundary_valves.loc[link_name, "type"] = "dbv"

#         # if it's a bit messy (i.e. not directly on the plot), could always
#         # represent with a string of `x`s -- i think the DBVs can be a bit
#         # long (maybe for the DBVs one at inlet and outlet -- TODO)
