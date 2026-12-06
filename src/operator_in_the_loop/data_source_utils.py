import datetime as dt
from typing import Dict, List

import geopandas as gpd
import pandas as pd
import wntr

from .infradb2.infradb2_types import SensorDataKind

def compute_source_heads(
    model: wntr.network.WaterNetworkModel,
    pressure_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
) -> pd.DataFrame:
    source_heads = pd.DataFrame()
    for _, epanet_node_id in enumerate(model.reservoir_name_list):
        asset_id = epanet_node_id_lookup_table.loc[
            epanet_node_id_lookup_table["EPANET Node ID"] == epanet_node_id
        ]["InfoWorks Node ID"].item()
    
        current_pressure_data = pressure_data[pressure_data["site_internal_id"] == asset_id]
        pressure = current_pressure_data["pressure"]
        elevation = current_pressure_data["elevation"]
        ground_offset = current_pressure_data["ground_offset"]

        timesteps = current_pressure_data["datetime"]
        total_head = pressure + elevation + ground_offset
        current_head = pd.DataFrame(
            data=[total_head.to_numpy()],
            index=[epanet_node_id],
            columns=timesteps.to_numpy()
        )

        if pd.notna(current_head).all().all():
            source_heads = pd.concat([source_heads, current_head])
    
    return source_heads

def update_dma_membership(
    network_gis: wntr.gis.network.WaterNetworkGIS,
    data_kind: SensorDataKind,
    dma_geometry: gpd.GeoDataFrame
) -> pd.DataFrame:
    match data_kind:
        case SensorDataKind.PRESSURE:
            # concanate relevant types that define nodes.
            model_geometry = pd.concat([network_gis.junctions[['geometry']], network_gis.reservoirs[['geometry']]])
            dma_membership = gpd.sjoin(model_geometry, dma_geometry[['name', 'geometry']], how='left', predicate='within')
        case SensorDataKind.FLOW:
            model_geometry = pd.concat([network_gis.pipes[['geometry']], network_gis.valves[['geometry']]])
            # this doesn't actually change the result, but its more conceptually correct.
            dma_membership = gpd.sjoin(model_geometry, dma_geometry[['name', 'geometry']], how='left', predicate='covered_by')
    

    dma_membership.drop(columns=["geometry", "index_right"], inplace=True)
    dma_membership.index.rename("name")
    dma_membership.rename(columns={"name_right": "dma_id"}, inplace=True)
    return dma_membership


# Manual overrides where spatial join DMA membership does not match the
# operational BWFL DMA layout.
_LINK_DMA_OVERRIDES = {
    "link_0014": "2296",
    "link_0132": "2005",
    "link_0173": "2005",
    "link_0344": "2005",
    "link_1151": "2296",
    "link_1252": "2296",
    "link_1515": "2306",
    "link_1534": "2005",
    "link_1637": "2005",
    "link_1657": "2306",
    "link_1664": "2005",
    "link_1802": "2306",
    "link_2106": "2306",
    "link_2122": "2005",
    "link_2164": "2296",
    "link_2221": "2005",
    "link_2306": "2005",
    # eventually put IVs in both DMAs for the UI
    "link_2527": "2302",
    "link_2614": "2306",
}

_DMA_REMAPS = {
    "1118": "2296",
    "2334": "2306",
    "2300": "2306",
    "2026": "2005",
    "2331": "2005",
}

# Valve inlet/outlet pressure sites resolved via sensor site name, then
# assigned to the DMA on the correct side of the split valve.
_VALVE_SITE_DMA_OVERRIDES = {
    "Stoke Lane PRV Outlet": "2306",
    "Snowdon Road DBV Outlet": "2306",
    "New Station Way DBV Outlet": "2306",
    "Lodge Causeway PRV Outlet": "2302",
    "Lodge Causeway PRV Inlet": "2005",
}


def apply_dma_adjustments(
    node_dma_membership: pd.DataFrame,
    link_dma_membership: pd.DataFrame,
    pressure_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for link_id, dma_id in _LINK_DMA_OVERRIDES.items():
        link_dma_membership.loc[link_id, "dma_id"] = dma_id

    for old_dma_id, new_dma_id in _DMA_REMAPS.items():
        node_dma_membership[node_dma_membership["dma_id"] == old_dma_id] = new_dma_id
        link_dma_membership[link_dma_membership["dma_id"] == old_dma_id] = new_dma_id

    # Split valve inlet/outlet nodes onto the DMA on each side of the valve.
    for site_name, dma_id in _VALVE_SITE_DMA_OVERRIDES.items():
        site_internal_id = (
            pressure_data[pressure_data["site_name"] == site_name]["site_internal_id"]
            .unique()
            .item()
        )
        epanet_node_id = epanet_node_id_lookup_table[
            epanet_node_id_lookup_table["InfoWorks Node ID"] == site_internal_id
        ]["EPANET Node ID"]
        node_dma_membership.loc[epanet_node_id, "dma_id"] = dma_id

    return node_dma_membership, link_dma_membership


def compute_residuals(
    data_kind: SensorDataKind,
    model: wntr.network.WaterNetworkModel,
    simulation_results: wntr.sim.SimulationResults,
    sensor_data: pd.DataFrame,
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame
) -> pd.DataFrame:
    residual_sensor_data = sensor_data.copy()
    for i, row in residual_sensor_data.iterrows():
        if pd.notna(row["datetime"]):
            current_datetime = dt.datetime.strptime(str(row["datetime"]), '%Y-%m-%d %H:%M:%S')
            midnight = current_datetime.replace(hour=0, minute=0, second=0)
            seconds = (current_datetime - midnight).total_seconds()
            match data_kind:
                case SensorDataKind.PRESSURE:
                    node_name = epanet_node_id_lookup_table.loc[
                        epanet_node_id_lookup_table[f"InfoWorks Node ID"] == row["site_internal_id"]
                    ][f"EPANET Node ID"]
                    if node_name.empty is False:
                        node_name = node_name.item()
                        ground_offset = row["ground_offset"]
                        if node_name in model.reservoir_name_list:
                            # reservoirs don't have correct values for pressure.
                            model_value = simulation_results.node["head"].loc[seconds, node_name].item()
                            measured_value = row["pressure"] + row["elevation"] + ground_offset
                        else:
                            model_value = simulation_results.node["pressure"].loc[seconds, node_name].item()
                            measured_value = row["pressure"]
                        residual_sensor_data.loc[i, "residual"] = measured_value - model_value
                case SensorDataKind.FLOW:
                    link_name = epanet_link_id_lookup_table.loc[
                        epanet_link_id_lookup_table[f"InfoWorks Link ID"] == row["site_internal_id"]
                    ][f"EPANET Link ID"]
                    link_name = link_name.item()
                    # converting to l/s
                    if link_name in model.link_name_list:
                        model_value = simulation_results.link["flowrate"].loc[seconds, link_name].item() * 1000
                    else:
                        # it's a split link
                        model_value = 0
                    measured_value = row["flow"]
                    residual_sensor_data.loc[i, "residual"] = measured_value - model_value

    return residual_sensor_data