from typing import Any, Dict, List

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import scipy.sparse as sp
import wntr

from ..infradb2.infradb2_types import SensorDataKind
from ..optimization_types import ProfileKind

PRESSURE_ZERO_THRESHOLD = 1

# CRITICAL_POINTS = ['node_2697', 'node_1266', 'node_2552', 'node_2661']
CRITICAL_POINTS = ["BWFL 22 (CP)", "BWFL 16i (CP)", "Admiral Cl (CP)", "BWFL 9 (CP)"]
# CRITICAL_POINTS = ["BWFL 16i (CP)"]


def critical_point_dataframe(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    pressure_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    updated_pressure: pd.DataFrame,
    uncertain_pressure: pd.DataFrame,
    head_uncertainty: float,
) -> pd.DataFrame:
    filtered_node_names = epanet_node_id_lookup_table[
        epanet_node_id_lookup_table["DMA ID"] == dma_id
    ]["EPANET Node ID"]
    filtered_internal_ids = epanet_node_id_lookup_table.loc[
        epanet_node_id_lookup_table["EPANET Node ID"].isin(filtered_node_names)
    ]["InfoWorks Node ID"]
    filtered_site_names = pressure_data.loc[
        pressure_data["site_internal_id"].isin(filtered_internal_ids)
    ]["site_name"].unique()
    site_name = next(cp for cp in CRITICAL_POINTS if cp in filtered_site_names)

    cp_internal_id = (
        pressure_data.loc[pressure_data["site_name"] == site_name]["site_internal_id"]
        .unique()
        .item()
    )
    node_name = epanet_node_id_lookup_table.loc[
        epanet_node_id_lookup_table["InfoWorks Node ID"] == cp_internal_id
    ]["EPANET Node ID"].item()
    junction_index = model.junction_name_list.index(node_name)
    uncertainty = abs(float(head_uncertainty))

    profiles = [
        (ProfileKind.IMPLEMENTED, simulation_results.node["pressure"][node_name]),
        (ProfileKind.RETUNED, updated_pressure.loc[junction_index]),
        (ProfileKind.BUFFERED, uncertain_pressure.loc[junction_index]),
    ]

    frames = []
    for profile_kind, pressures in profiles:
        frame = pd.DataFrame(pressures)
        frame.columns = ["value"]
        frame["profile_kind"] = profile_kind
        frame["site_name"] = site_name
        frame["uncertainty"] = uncertainty
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def sensor_map_dataframe(
    sensor_data: pd.DataFrame,
    data_kind: SensorDataKind,
    dma_id: str,
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    timestep_count: int,
) -> pd.DataFrame:
    data_column = data_kind.label.lower()

    rows: List[Dict[str, Any]] = []
    # ideally we would use an ID, but those aren't always unique between sites;
    # site names emperically seem to be unique.
    for site_name in sensor_data["site_name"].unique():
        site_sensor_data = sensor_data[sensor_data["site_name"] == site_name]

        match data_kind:
            case SensorDataKind.PRESSURE:
                node_name = epanet_node_id_lookup_table.loc[
                    epanet_node_id_lookup_table["InfoWorks Node ID"]
                    == site_sensor_data["site_internal_id"].unique().item()
                ]["EPANET Node ID"].item()
                current_dma_id = epanet_node_id_lookup_table.at[node_name, "DMA ID"]
            case SensorDataKind.FLOW:
                link_name = epanet_link_id_lookup_table.loc[
                    epanet_link_id_lookup_table["InfoWorks Link ID"]
                    == site_sensor_data["site_internal_id"].unique().item()
                ]["EPANET Link ID"].item()
                current_dma_id = epanet_link_id_lookup_table.at[link_name, "DMA ID"]

        if current_dma_id != dma_id:
            continue

        eps = 0.01
        received_count = int(site_sensor_data[data_column].count())
        # Keep eps so seaborn pointsize still works when all counts match.
        reading_count = received_count + eps
        valid_count = received_count
        reading_proportion_nonzero = 1.0
        if data_kind == SensorDataKind.PRESSURE:
            valid_count = int(
                site_sensor_data[
                    site_sensor_data[data_column] > PRESSURE_ZERO_THRESHOLD
                ].shape[0]
            )
            if reading_count > eps:
                reading_proportion_nonzero = valid_count / reading_count

        rows.append(
            {
                "x": site_sensor_data["longitude"].unique().item(),
                "y": site_sensor_data["latitude"].unique().item(),
                "device_kind": site_sensor_data["device_kind"].unique().item(),
                "reading_count": reading_count,
                "received_count": received_count,
                "valid_count": valid_count,
                "timestep_count": int(timestep_count),
                "reading_proportion_nonzero": reading_proportion_nonzero,
                "site_name": site_name,
            }
        )

    return pd.DataFrame(rows)


def pressure_boxplot_dataframe(
    model: wntr.network.WaterNetworkModel,
    dma_id: str,
    epanet_node_id_lookup_table: pd.DataFrame,
    simulation_results: wntr.sim.SimulationResults,
    updated_pressure: pd.DataFrame,
    uncertain_pressure: pd.DataFrame,
) -> pd.DataFrame:
    filtered_node_names = epanet_node_id_lookup_table[
        epanet_node_id_lookup_table["DMA ID"] == dma_id
    ]["EPANET Node ID"]
    sim_pressure = simulation_results.node["pressure"].T.drop(
        index=model.reservoir_name_list
    )
    demand = simulation_results.node["demand"].T.drop(index=model.reservoir_name_list)
    service = pd.melt(demand.loc[filtered_node_names])["value"] > 0

    profiles = [
        (ProfileKind.IMPLEMENTED, sim_pressure),
        (ProfileKind.RETUNED, updated_pressure),
        (ProfileKind.BUFFERED, uncertain_pressure),
    ]

    frames = []
    for profile_kind, profile_pressure in profiles:
        profile_pressure.index = sim_pressure.index
        frame = pd.melt(profile_pressure.loc[filtered_node_names])
        frame["service"] = service
        frame["profile_kind"] = profile_kind
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def prv_series(
    model: wntr.network.WaterNetworkModel,
    flows: pd.DataFrame,
    junction_heads: pd.DataFrame,
    junction_elevations: NDArray[np.float_],
    A12: sp.csr_matrix,
    valve_model_map: dict,
    epanet_link_id_lookup_table: pd.DataFrame,
    flow_data: pd.DataFrame,
) -> List[tuple]:
    series = []
    for prv_name in valve_model_map["prv_link"]:
        link_index = model.link_name_list.index(prv_name)
        internal_id = epanet_link_id_lookup_table.loc[
            epanet_link_id_lookup_table["EPANET Link ID"] == prv_name
        ]["InfoWorks Link ID"].item()
        site_name = (
            flow_data.loc[flow_data["site_internal_id"] == internal_id]["site_name"]
            .unique()
            .item()
        )

        # remembering in implies flowing into
        in_index = A12[link_index].indices[
            np.where(A12[link_index].data == 1)[0].item()
        ]
        outlet_pressure = junction_heads.iloc[in_index] - junction_elevations[in_index]
        series.append((site_name, flows.iloc[link_index], outlet_pressure))
    return series

