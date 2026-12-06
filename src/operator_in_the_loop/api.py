from dataclasses import dataclass, field
import datetime as dt
import json
import os

from dotenv import load_dotenv
import geopandas as gpd
import pandas as pd
import wntr

from .optimization_types import *
from .data_source_utils import *
from .plotting.plotting_plotly import (
    plot_combined_sensor_map_plotly,
    plot_critical_point_plotly,
    plot_flow_modulation_plotly,
    plot_pressure_boxplot_plotly,
    plot_residuals_plotly,
    plot_time_based_flow_modulation_plotly,
)
from .infradb2.fetch_sensor_data import SensorDataKind
from .optimize import optimize
from .update_model import *


DMA_COMMON_NAMES: Dict[str, str] = {
    "2005": "Woodland Way",
    "2296": "Stoke Lane",
    "2302": "Lodge Causeway",
    "2306": "Coldharbour Lane",
}

@dataclass
class DataSources:
    model: wntr.network.WaterNetworkModel
    network_gis: wntr.gis.network.WaterNetworkGIS
    flow_map: Dict
    epanet_node_id_lookup_table: pd.DataFrame
    epanet_link_id_lookup_table: pd.DataFrame
    valve_model_map: Dict
    timesteps: List[dt.time]
    pressure_devices: pd.DataFrame
    flow_devices: pd.DataFrame
    pressure_data: pd.DataFrame
    flow_data: pd.DataFrame
    dmas: List


def load_data_sources() -> DataSources:
    load_dotenv()

    def require_env(name: str) -> str:
        value = os.getenv(name)
        if not value:
            raise ValueError(f"{name} must be set in environment.")
        return value

    model_path = require_env("MODEL_PATH")
    dma_geometry_path = require_env("DMA_GEOMETRY_PATH")
    flow_map_path = require_env("FLOW_MAP_PATH")
    epanet_id_lookup_path = require_env("EPANET_ID_LOOKUP_PATH")
    valve_model_map_path = require_env("VALVE_MODEL_MAP_PATH")
    pressure_devices_path = require_env("PRESSURE_DEVICES_PATH")
    flow_devices_path = require_env("FLOW_DEVICES_PATH")
    pressure_path = require_env("PRESSURE_DATA_PATH")
    flow_path = require_env("FLOW_DATA_PATH")
    resolution_minutes = require_env("RESOLUTION_MINUTES")
    timestep_count = require_env("TIMESTEP_COUNT")

    # TODO: Call `fetch_sensor_data` to load live pressure and flow data if
    # missing from environment.

    model = wntr.network.WaterNetworkModel(model_path)
    gis_model = wntr.network.WaterNetworkModel(model_path)
    network_gis = wntr.network.to_gis(gis_model)
    network_gis.set_crs(crs="EPSG:27700")
    network_gis.to_crs(crs="EPSG:4326")

    dma_geometry = gpd.read_file(dma_geometry_path).to_crs(4326)

    node_dma_membership = update_dma_membership(
        network_gis=network_gis,
        data_kind=SensorDataKind.PRESSURE,
        dma_geometry=dma_geometry,
    )

    link_dma_membership = update_dma_membership(
        network_gis=network_gis,
        data_kind=SensorDataKind.FLOW,
        dma_geometry=dma_geometry,
    )

    flow_map = json.load(open(flow_map_path))

    epanet_node_id_lookup_table = pd.read_excel(
        epanet_id_lookup_path,
        sheet_name="Nodes",
        dtype={"DMA ID": str},
    )

    epanet_link_id_lookup_table = pd.read_excel(
        epanet_id_lookup_path,
        sheet_name="Links",
        dtype={"DMA ID": str},
    )

    # because the PRV data doesn't translate when the INP model is generated from
    # Infoworks, and the PRV location info is side-packed.
    valve_model_map = json.load(open(valve_model_map_path))

    resolution = dt.timedelta(minutes=int(resolution_minutes))
    timesteps = [
        (dt.datetime.combine(dt.date.min, dt.time()) + i * resolution).time()
        for i in range(int(timestep_count))
    ]

    pressure_devices = pd.read_excel(
        pressure_devices_path,
        sheet_name="master_device_list",
        dtype={"Asset ID": str},
    )
    flow_devices = pd.read_excel(flow_devices_path, dtype={"Asset ID": str})

    pressure_data = pd.read_csv(
        pressure_path,
        dtype={"site_internal_id": str},
        index_col=0,
    )
    flow_data = pd.read_csv(
        flow_path,
        dtype={"site_internal_id": str},
        index_col=0,
    )

    node_dma_membership, link_dma_membership = apply_dma_adjustments(
        node_dma_membership=node_dma_membership,
        link_dma_membership=link_dma_membership,
        pressure_data=pressure_data,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
    )

    # Lookup tables are the source of truth for DMA membership.
    epanet_node_id_lookup_table["DMA ID"] = (
        node_dma_membership.loc[epanet_node_id_lookup_table["EPANET Node ID"]][
            "dma_id"
        ].to_numpy()
    )
    epanet_link_id_lookup_table["DMA ID"] = (
        link_dma_membership.loc[epanet_link_id_lookup_table["EPANET Link ID"]][
            "dma_id"
        ].to_numpy()
    )
    dmas = sorted(
        set(epanet_node_id_lookup_table["DMA ID"]).union(
            set(epanet_link_id_lookup_table["DMA ID"])
        ),
        key=str,
    )

    epanet_node_id_lookup_table = epanet_node_id_lookup_table.set_index(
        "EPANET Node ID", drop=False
    )
    epanet_link_id_lookup_table = epanet_link_id_lookup_table.set_index(
        "EPANET Link ID", drop=False
    )

    return DataSources(
        model=model,
        network_gis=network_gis,
        flow_map=flow_map,
        epanet_node_id_lookup_table=epanet_node_id_lookup_table,
        epanet_link_id_lookup_table=epanet_link_id_lookup_table,
        valve_model_map=valve_model_map,
        timesteps=timesteps,
        pressure_devices=pressure_devices,
        flow_devices=flow_devices,
        pressure_data=pressure_data,
        flow_data=flow_data,
        dmas=dmas,
    )


def update_model(data_sources: DataSources) -> None:
    source_heads_from_data = compute_source_heads(
        model=data_sources.model,
        pressure_data=data_sources.pressure_data,
        epanet_node_id_lookup_table=data_sources.epanet_node_id_lookup_table,
    )

    update_source_heads_for_model(
        model=data_sources.model, 
        source_heads=source_heads_from_data
    )

    # Currently, this closes both IVs and DBVs.
    update_isolation_valve_settings_for_model(
        model=data_sources.model, 
        valve_model_map=data_sources.valve_model_map
    )

    update_prv_settings_for_model(
        model=data_sources.model,
        pressure_data=data_sources.pressure_data,
        valve_model_map=data_sources.valve_model_map,
        epanet_node_id_lookup_table=data_sources.epanet_node_id_lookup_table,
        timesteps=data_sources.timesteps,
    )

    # don't scale at reservoir indexes; junctions only
    reservoir_indexes = data_sources.epanet_node_id_lookup_table[
        data_sources.epanet_node_id_lookup_table["EPANET Node ID"].isin(
            data_sources.model.reservoir_name_list
        )
    ].index
    scale_demands_for_model(
        model=data_sources.model,
        flow_data=data_sources.flow_data,
        flow_map=data_sources.flow_map,
        epanet_id_lookup_table=data_sources.epanet_node_id_lookup_table.drop(
            reservoir_indexes
        )
    )


@dataclass
class DataModel:
    data_sources: DataSources
    simulation_results: wntr.sim.SimulationResults
    residual_pressure_data: pd.DataFrame
    residual_flow_data: pd.DataFrame
    opt_params: OptimizationParameters
    decision_vars: DecisionVariableCollection
    azp: Dict[ProfileKind, float]
    dma_uncertainties: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def load_properties(cls):
        data_sources = load_data_sources()
        update_model(data_sources)

        data_sources.model.convert_controls_to_rules()

        simulator = wntr.sim.EpanetSimulator(data_sources.model)
        simulation_results = simulator.run_sim()

        residual_pressure_data = compute_residuals(
            data_kind=SensorDataKind.PRESSURE,
            model=data_sources.model,
            simulation_results=simulation_results,
            sensor_data=data_sources.pressure_data,
            epanet_node_id_lookup_table=data_sources.epanet_node_id_lookup_table,
            epanet_link_id_lookup_table=data_sources.epanet_link_id_lookup_table,
        )

        residual_flow_data = compute_residuals(
            data_kind=SensorDataKind.FLOW,
            model=data_sources.model,
            simulation_results=simulation_results,
            sensor_data=data_sources.flow_data,
            epanet_node_id_lookup_table=data_sources.epanet_node_id_lookup_table,
            epanet_link_id_lookup_table=data_sources.epanet_link_id_lookup_table,
        )

        opt_params=OptimizationParameters.from_data_sources(
                model=data_sources.model,
                simulation_results=simulation_results,
                valve_model_map=data_sources.valve_model_map,
            )

        data_model = cls(
            data_sources=data_sources,
            simulation_results=simulation_results,
            residual_pressure_data=residual_pressure_data,
            residual_flow_data=residual_flow_data,
            opt_params=opt_params,
            decision_vars=DecisionVariableCollection(),
            azp={},
        )
        data_model.load_environment_opt_results()
        return data_model

    def load_environment_opt_results(self) -> None:
        load_dotenv()
        retuned_paths = [
            os.getenv("RETUNED_FLOW_DECISION_PATH"),
            os.getenv("RETUNED_HEAD_DECISION_PATH"),
            os.getenv("RETUNED_ETA_DECISION_PATH"),
            os.getenv("RETUNED_AZP_PATH"),
        ]
        buffered_paths = [
            os.getenv("BUFFERED_FLOW_DECISION_PATH"),
            os.getenv("BUFFERED_HEAD_DECISION_PATH"),
            os.getenv("BUFFERED_ETA_DECISION_PATH"),
            os.getenv("BUFFERED_AZP_PATH"),
            os.getenv("UNCERTAINTY_PATH"),
        ]

        azp_initial_retuned = None
        azp_initial_buffered = None

        if any(retuned_paths):
            if not all(retuned_paths):
                raise ValueError(
                    "All retuned paths must be set on the environment."
                )
            flow_path, head_path, eta_path, azp_path = retuned_paths
            self.decision_vars.retuned = DecisionVariables(
                flows=pd.read_csv(flow_path, index_col=0),
                junction_heads=pd.read_csv(head_path, index_col=0),
                prv_headloss=pd.read_csv(eta_path, index_col=0),
            )
            azp_row = pd.read_csv(azp_path, index_col=0).iloc[0]
            azp_initial_retuned = float(azp_row["AZP_initial"])
            self.azp[ProfileKind.RETUNED] = float(azp_row["AZP_final"])

        if any(buffered_paths):
            if not all(buffered_paths):
                raise ValueError(
                    "All buffered paths must be set on the environment."
                )
            flow_path, head_path, eta_path, azp_path, uncertainty_path = buffered_paths
            self.decision_vars.buffered = DecisionVariables(
                flows=pd.read_csv(flow_path, index_col=0),
                junction_heads=pd.read_csv(head_path, index_col=0),
                prv_headloss=pd.read_csv(eta_path, index_col=0),
            )
            azp_row = pd.read_csv(azp_path, index_col=0).iloc[0]
            azp_initial_buffered = float(azp_row["AZP_initial"])
            self.azp[ProfileKind.BUFFERED] = float(azp_row["AZP_final"])

            self.dma_uncertainties = {
                str(dma): value
                for dma, value in pd.read_csv(uncertainty_path, index_col=0)["0"].items()
            }
            self.opt_params.junction_uncertanties = (
                self.data_sources.epanet_node_id_lookup_table["DMA ID"]
                .map(self.dma_uncertainties)
                .to_numpy()
            )

        if (
            azp_initial_retuned is not None
            and azp_initial_buffered is not None
            and azp_initial_retuned != azp_initial_buffered
        ):
            raise ValueError(
                "Retuned and buffered AZP_initial values must be equal."
            )
        
        self.azp[ProfileKind.IMPLEMENTED] = azp_initial_retuned

    def run_optimization(
        self, profile_kind: ProfileKind, dma_uncertainties: Dict | None = None
    ):
        match profile_kind:
            case ProfileKind.IMPLEMENTED:
                raise ValueError(
                    "Optimization unnecessary for profile_kind: %s", profile_kind
                )
            case ProfileKind.RETUNED:
                self.opt_params.junction_uncertanties = None
            case ProfileKind.BUFFERED:
                if not dma_uncertainties:
                    raise ValueError(
                        "dma_uncertainties required for buffered optimization"
                    )
                self.dma_uncertainties = {
                    str(dma_id): float(value)
                    for dma_id, value in dma_uncertainties.items()
                }
                self.opt_params.junction_uncertanties = (
                    self.data_sources.epanet_node_id_lookup_table["DMA ID"]
                    .map(self.dma_uncertainties)
                    .to_numpy()
                )

        (decision_vars, azp_initial, azp_final) = optimize(parameters=self.opt_params)
        setattr(self.decision_vars, profile_kind, decision_vars)
        self.azp[ProfileKind.IMPLEMENTED] = azp_initial
        self.azp[profile_kind] = azp_final

    def sensor_map_plot(self, dma_id: str):
        return plot_combined_sensor_map_plotly(
            network_gis=self.data_sources.network_gis,
            pressure_sensor_data=self.residual_pressure_data,
            flow_sensor_data=self.residual_flow_data,
            valve_map=self.data_sources.valve_model_map,
            dma_id=dma_id,
            epanet_node_id_lookup_table=self.data_sources.epanet_node_id_lookup_table,
            epanet_link_id_lookup_table=self.data_sources.epanet_link_id_lookup_table,
            timesteps=self.data_sources.timesteps,
        )

    def residual_heatmap_plot(self, dma_id: str, data_kind: SensorDataKind):
        match data_kind:
            case SensorDataKind.PRESSURE:
                residual_sensor_data = self.residual_pressure_data
            case SensorDataKind.FLOW:
                residual_sensor_data = self.residual_flow_data
        return plot_residuals_plotly(
            epanet_node_id_lookup_table=self.data_sources.epanet_node_id_lookup_table,
            epanet_link_id_lookup_table=self.data_sources.epanet_link_id_lookup_table,
            residual_sensor_data=residual_sensor_data,
            data_kind=data_kind,
            timesteps=self.data_sources.timesteps,
            dma_id=dma_id,
            dmas=self.data_sources.dmas,
        )

    def pressure_boxplot_plot(self, dma_id: str):
        reservoir_indexes = self.data_sources.epanet_node_id_lookup_table[
            self.data_sources.epanet_node_id_lookup_table["EPANET Node ID"].isin(
                self.data_sources.model.reservoir_name_list
            )
        ].index
        return plot_pressure_boxplot_plotly(
            model=self.data_sources.model,
            dma_id=dma_id,
            epanet_node_id_lookup_table=self.data_sources.epanet_node_id_lookup_table.drop(
                reservoir_indexes
            ),
            simulation_results=self.simulation_results,
            decision_vars=self.decision_vars,
            junction_elevations=self.opt_params.junction_elevations,
        )

    def critical_point_plot(self, dma_id: str):
        elevations = self.opt_params.junction_elevations
        updated_pressure = pd.DataFrame(
            self.decision_vars.retuned.junction_heads
        ).sub(elevations, axis=0)
        uncertain_pressure = pd.DataFrame(
            self.decision_vars.buffered.junction_heads
        ).sub(elevations, axis=0)
        return plot_critical_point_plotly(
            model=self.data_sources.model,
            dma_id=dma_id,
            pressure_data=self.residual_pressure_data,
            epanet_node_id_lookup_table=self.data_sources.epanet_node_id_lookup_table,
            simulation_results=self.simulation_results,
            updated_pressure=updated_pressure,
            uncertain_pressure=uncertain_pressure,
            timesteps=self.data_sources.timesteps,
            head_uncertainty=self._head_uncertainty_for_dma(dma_id),
        )

    def _head_uncertainty_for_dma(self, dma_id: str) -> float:
        values = self.opt_params.junction_uncertanties
        if values is None:
            return 0.0
        mask = (
            self.data_sources.epanet_node_id_lookup_table["DMA ID"].to_numpy()
            == dma_id
        )
        matched = values[mask]
        return float(matched[0]) if len(matched) else 0.0

    def time_based_flow_modulation_plot(self, profile_kind: ProfileKind):
        flows, junction_heads = profile_kind.flow_modulation(
            self.simulation_results,
            self.decision_vars,
            self.data_sources.model.junction_name_list,
        )
        return plot_time_based_flow_modulation_plotly(
            model=self.data_sources.model,
            flows=flows,
            junction_heads=junction_heads,
            junction_elevations=self.opt_params.junction_elevations,
            A12=self.opt_params.incidence_matrixes.A12,
            valve_model_map=self.data_sources.valve_model_map,
            epanet_link_id_lookup_table=self.data_sources.epanet_link_id_lookup_table,
            flow_data=self.data_sources.flow_data,
            timesteps=self.data_sources.timesteps,
        )

    def flow_modulation_plot(self, profile_kind: ProfileKind):
        flows, junction_heads = profile_kind.flow_modulation(
            self.simulation_results,
            self.decision_vars,
            self.data_sources.model.junction_name_list,
        )
        return plot_flow_modulation_plotly(
            model=self.data_sources.model,
            flows=flows,
            junction_heads=junction_heads,
            junction_elevations=self.opt_params.junction_elevations,
            A12=self.opt_params.incidence_matrixes.A12,
            valve_model_map=self.data_sources.valve_model_map,
            epanet_link_id_lookup_table=self.data_sources.epanet_link_id_lookup_table,
            flow_data=self.data_sources.flow_data,
        )
