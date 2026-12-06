import datetime as dt
import logging
import math
from typing import Any, Dict, List, NewType

import geopandas as gpd
import numpy as np
import pandas as pd
import wntr
import wntr.gis.network

VALVE_OPEN_HEADLOSS_COEF = 1e-4
VALVE_CLOSE_HEADLOSS_COEF = 1e4


def update_source_heads_for_model(
    model: wntr.network.WaterNetworkModel, source_heads: pd.DataFrame
):
    for _, (reservoir_name, reservoir) in enumerate(model.reservoirs()):
        if reservoir_name in source_heads.index:
            pattern = source_heads.loc[reservoir_name].to_numpy()
            # TODO: enforce 96 datetimes in fetch_sensor_data
            if np.isnan(pattern).any() == False and len(pattern) == 96:
                pattern_name = reservoir_name + "_head"
                model.add_pattern(pattern_name, pattern)
                reservoir.base_head = 1
                reservoir.head_pattern_name = pattern_name
            else:
                logging.error(
                    "Using existing model value at %s; failed to update using emperical data.",
                    reservoir_name,
                )
        else:
            logging.error(
                "Using existing model value at %s; failed to update using emperical data.",
                reservoir_name,
            )


def update_isolation_valve_settings_for_model(
    model: wntr.network.WaterNetworkModel, valve_model_map: Dict[str, List[Any]]
):
    # Boundary valves are isolation valves in the field lab atm.
    for iv in valve_model_map["iv_link"] + valve_model_map["dbv_link"]:
        link = model.get_link(iv)
        link.inital_status = wntr.network.base.LinkStatus.Active
        # per EPANET user manual, TCV settings describe loss coefficient (K).
        link.initial_setting = VALVE_CLOSE_HEADLOSS_COEF


def update_boundary_valve_settings_for_model(
    model: wntr.network.WaterNetworkModel,
    pressure_data: pd.DataFrame,
    flow_data: pd.DataFrame,
    valve_model_map: Dict[str, List[Any]],
    epanet_node_id_lookup_table: pd.DataFrame,
    epanet_link_id_lookup_table: pd.DataFrame,
    timesteps: List[dt.time],
):
    for dbv in valve_model_map["dbv_link"]:
        link = model.get_link(dbv)
        link.initial_status = wntr.network.base.LinkStatus.Active
        # per EPANET user manual, TCV settings describe loss coefficient (K).
        link.initial_setting = VALVE_OPEN_HEADLOSS_COEF

        link_asset_id = epanet_link_id_lookup_table.loc[
            epanet_link_id_lookup_table["EPANET Link ID"] == link.name
        ]["InfoWorks Link ID"].item()
        start_node_asset_id = epanet_node_id_lookup_table.loc[
            epanet_node_id_lookup_table["EPANET Node ID"] == link.start_node_name
        ]["InfoWorks Node ID"].item()
        end_node_asset_id = epanet_node_id_lookup_table.loc[
            epanet_node_id_lookup_table["EPANET Node ID"] == link.end_node_name
        ]["InfoWorks Node ID"].item()

        start_pressure = pressure_data[
            pressure_data["site_internal_id"] == start_node_asset_id
        ]["pressure"].to_numpy()
        end_pressure = pressure_data[
            pressure_data["site_internal_id"] == end_node_asset_id
        ]["pressure"].to_numpy()

        flow = flow_data[flow_data["site_internal_id"] == link_asset_id][
            "flow"
        ].to_numpy()

        # if any timestamps have nil values, fall back to default values for the
        # full time horizon.
        if (
            np.isnan(start_pressure).any() == False
            and np.isnan(end_pressure).any() == False
            and np.isnan(flow).any() == False
            and len(start_pressure) == len(timesteps)
            and len(end_pressure) == len(timesteps)
            and len(flow) == len(timesteps)
            and (flow == 0).any() == False
        ):
            # per Bradley's implementation.
            # TODO: Explore using head rather than pressure.
            K = (
                abs(start_pressure - end_pressure)
                * 2
                * 9.81
                * math.pi**2
                * link.diameter**4
            ) / (abs(flow) ** 2 * 4**2)
            np.clip(K, VALVE_OPEN_HEADLOSS_COEF, VALVE_CLOSE_HEADLOSS_COEF)
        else:
            # per Ivan, boundary valves are actually always closed.
            K = [VALVE_CLOSE_HEADLOSS_COEF for _ in timesteps]

        for t, timestep in enumerate(timesteps):
            time_str = timestep.strftime("%H:%M")
            name = dbv + "_control_" + time_str
            time_condition = wntr.network.controls.SimTimeCondition(
                model, None, time_str
            )
            # per EPANET user manual, TCV settings describe loss coefficient (K).
            control_action = wntr.network.controls.ControlAction(link, "setting", K[t])
            rule = wntr.network.controls.Rule(time_condition, control_action, name=name)
            model.add_control(name, rule)


def update_prv_settings_for_model(
    model: wntr.network.WaterNetworkModel,
    pressure_data: pd.DataFrame,
    valve_model_map: Dict[str, List[Any]],
    epanet_node_id_lookup_table: pd.DataFrame,
    timesteps: List[dt.time],
):
    for i, prv in enumerate(valve_model_map["prv_link"]):
        link = model.get_link(prv)
        outlet_node = None
        inlet_node = None
        if valve_model_map["prv_dir"][i] == 1:
            outlet_node = link.end_node_name
            inlet_node = link.start_node_name
        elif valve_model_map["prv_dir"][i] == -1:
            outlet_node = link.start_node_name
            inlet_node = link.end_node_name
        outlet_node_asset_id = epanet_node_id_lookup_table.loc[
            epanet_node_id_lookup_table["EPANET Node ID"] == outlet_node
        ]["InfoWorks Node ID"].item()
        # workaround for Coldharbour Lane not having unique IDs for its inlet/outlet in InfraDB2.
        if outlet_node_asset_id == "733663782-656061690":
            outlet_pressure = pressure_data[
                pressure_data["site_name"] == "Coldharbour Lane PRV Outlet"
            ]["pressure"].to_numpy()
        else:
            outlet_pressure = pressure_data[
                pressure_data["site_internal_id"] == outlet_node_asset_id
            ]["pressure"].to_numpy()

        # TODO: enforce 96 datetimes in fetch_sensor_data
        if np.isnan(outlet_pressure).any() or len(outlet_pressure) < 96:
            logging.error(
                "Using existing model value at %s; failed to update using emperical data.",
                prv,
            )
            outlet_pressure = [valve_model_map["prv_settings"][i] for _ in timesteps]

        model.remove_link(prv)
        # per EPANET user manual, PRV (default) settings describe outlet
        # pressure head.
        model.add_valve(
            prv,
            inlet_node,
            outlet_node,
            diameter=link.diameter,
            minor_loss=VALVE_OPEN_HEADLOSS_COEF,
            initial_setting=outlet_pressure[0],
            initial_status=wntr.network.base.LinkStatus.Active,
        )
        for t, timestep in enumerate(timesteps):
            time_str = timestep.strftime("%H:%M")
            name = prv + "_control_" + time_str
            time_condition = wntr.network.controls.SimTimeCondition(
                model, None, time_str
            )
            # per EPANET user manual, PRV (default) settings describe outlet
            # pressure head.
            control_action = wntr.network.controls.ControlAction(
                link, "setting", outlet_pressure[t]
            )
            rule = wntr.network.controls.Rule(time_condition, control_action, name=name)
            model.add_control(name, rule)


def scale_demands_for_model(
    model: wntr.network.WaterNetworkModel,
    flow_data: pd.DataFrame,
    flow_map: Dict[str, Dict[str, List[str]]],
    epanet_id_lookup_table: pd.DataFrame,
) -> pd.DataFrame:

    for dma_id, current_flow_terminals in flow_map.items():
        current_junction_names = epanet_id_lookup_table.loc[
            epanet_id_lookup_table["DMA ID"] == dma_id
        ]["EPANET Node ID"].to_numpy()

        flow_in = (
            flow_data[flow_data["site_name"].isin(current_flow_terminals["flow_in"])]
            .groupby("datetime")["flow"]
            .sum()
        )
        flow_out = (
            flow_data[flow_data["site_name"].isin(current_flow_terminals["flow_out"])]
            .groupby("datetime")["flow"]
            .sum()
        )
        net_flow = flow_in.sub(flow_out, fill_value=0)

        base_demand = pd.Series(index=current_junction_names)
        for junction_name in current_junction_names:
            junction = model.get_node(junction_name)
            current_base_demand = 0
            for demand in junction.demand_timeseries_list:
                if demand.pattern is not None:
                    current_base_demand += demand.base_value
            base_demand.loc[junction_name] = current_base_demand

        # multiply by 1000 to convert from m^3/s to l/s.
        total_base_demand = base_demand.sum() * 1000

        scaling_factors = net_flow / total_base_demand
        pattern_name = dma_id + "_scale_factor"
        model.add_pattern(pattern_name, scaling_factors.to_numpy())

        for junction_name in current_junction_names:
            junction = model.get_node(junction_name)
            junction.demand_timeseries_list.clear()
            junction.add_demand(base_demand.loc[junction_name], pattern_name)
