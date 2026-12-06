from typing import Any, Dict, List, NewType
import math
from enum import StrEnum, auto, nonmember

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import scipy.sparse as sp
import wntr
import wntr.sim.results

DMAID = NewType("DMAID", str)
BWFLID = NewType("BWFLID", str)

ValveMap = Dict[str, List[Any]]
# TODO: update Python to 3.11+ and use StrEnum.
# class FlowMapKey(StrEnum):
#     FLOW_IN = 'flow_in'
#     FLOW_OUT = 'flow_out'
# TODO: update Python to 3.11+ and use StrEnum.
FlowMap = Dict[DMAID, Dict[str, List[BWFLID]]]


@dataclass
class IncidenceMatrices:
    A12: NDArray[np.int_]
    A10: NDArray[np.int_]

    @classmethod
    def from_model(cls, model: wntr.network.WaterNetworkModel):
        link_junction = np.zeros((model.num_links, model.num_junctions), dtype=int)
        link_reservoir = np.zeros((model.num_links, model.num_reservoirs), dtype=int)
        # start node implies -1 as flow is leaving, end node implies 1 as
        # flow is entering (flow is from the link's start to end node;
        # confirmed via EPANET).
        for i, (_, link) in enumerate(model.links()):
            for j, (junction_name, _) in enumerate(model.junctions()):
                if link.start_node_name == junction_name:
                    link_junction[i, j] = -1
                elif link.end_node_name == junction_name:
                    link_junction[i, j] = 1
            for k, (reservoir_name, _) in enumerate(model.reservoirs()):
                if link.start_node_name == reservoir_name:
                    link_reservoir[i, k] = -1
                elif link.end_node_name == reservoir_name:
                    link_reservoir[i, k] = 1
        # store as Compressed Sparse Row matrices to save space.
        return cls(A12=sp.csr_matrix(link_junction), A10=sp.csr_matrix(link_reservoir))


@dataclass
class DecisionVariables:
    """A structure representing the decision variables considered in the
    optimization problem.

    :param: flows: Also known as q. Units are m^3/s. Indexed by link index;
    columns correspond to timestamps.
    :param: junction_heads: Also known as h. Units are m. Indexed by junction
    index; columns correspond to timestamps.
    :param prv_headloss: Also known as eta. In meters. Indexed by pressure
    reducing valve (PRV) index; columns correspond to timestamps.
    """

    flows: pd.DataFrame
    junction_heads: pd.DataFrame
    prv_headloss: pd.DataFrame


@dataclass
class DecisionVariableCollection:
    retuned: DecisionVariables | None = None
    buffered: DecisionVariables | None = None


class ProfileKind(StrEnum):
    IMPLEMENTED = auto()
    RETUNED = auto()
    BUFFERED = auto()
    ORDER = nonmember((IMPLEMENTED, RETUNED, BUFFERED))

    def flow_modulation(
        self,
        simulation_results: wntr.sim.results.SimulationResults,
        decision_vars: DecisionVariableCollection,
        junction_name_list: list[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        match self:
            case ProfileKind.IMPLEMENTED:
                return (
                    simulation_results.link["flowrate"].T,
                    simulation_results.node["head"][junction_name_list].T,
                )
            case ProfileKind.RETUNED | ProfileKind.BUFFERED:
                profile_vars = getattr(decision_vars, self)
                return profile_vars.flows, profile_vars.junction_heads


@dataclass
class OptimizationParameters:
    """
    TODO

    :param: incidence_matrixes: Matrices describing the incidence between
    source, junction and link indices.
    :param: prv_link_index_map: map of PRV indices to the link indexes they
    correspond to in the incidence matrices.
    :param source_heads: A data frame describing the known heads at each source
    over the time horizon. Also known as h0. Indexed by source index; columns
    correspond to time increments.
    :param junction_elevations: Elevation at each junction. Indexed by junction.
    :param junction_weights: The weights to apply to the loss function. Indexed
    by junctino index.
    :param: scaled_demands: A data frame expressing the demand in m^3/s
    at each juncion node. Modelled demand should be scaled by real-world data.
    Indexed by junction node index; columns correspond to time increments.
    :param: link_headloss_coefficients: ...
    :param: timestamp_count: The number of timestamps (time increments) to
    optimize for.
    :param: initial_estimates: Initial estimates of the decision variables
    used to start the optimization solver.
    """

    incidence_matrixes: IncidenceMatrices
    prv_link_index_map: NDArray[np.int_]
    source_heads: pd.DataFrame
    junction_elevations: NDArray[np.float_]
    junction_weights: NDArray[np.float_]
    scaled_demands: pd.DataFrame
    headloss_exponents: NDArray[np.float_]
    resistance_coefficients: NDArray[np.float_]
    timestep_count: int
    initial_estimates: DecisionVariables
    junction_uncertanties: NDArray[np.float_] | None = None

    @classmethod
    def from_data_sources(
        cls,
        model: wntr.network.WaterNetworkModel,
        simulation_results: wntr.sim.results.SimulationResults,
        valve_model_map: ValveMap,
        junction_uncertanties: NDArray[np.float_] | None = None,
    ):

        def junction_weights_from_model(
            model: wntr.network.WaterNetworkModel,
            incidence_matrixes: IncidenceMatrices,
        ) -> NDArray[np.float_]:
            """Calculate objective function weights normalized via pipe length flowing into
            and out of each junction.

            TODO

            """

            total = 0
            weights = np.zeros(model.num_junctions)
            for link_index, (_, link) in enumerate(model.links()):
                for junction_index in incidence_matrixes.A12[link_index].indices:
                    weight = 0
                    match link:
                        case wntr.network.Pipe() as pipe:
                            weight = pipe.length / 2
                        case wntr.network.Valve() as valve:
                            # TODO: why 2*D? copied from Bradley's implementation.
                            weight = valve.diameter
                        case wntr.network.Pump() as pump:
                            raise Exception(
                                f"Support not yet available for \{pump.link_type}"
                            )
                        case _:
                            raise Exception(f"Unexpected link_type: \{link.link_type}")
                    weights[junction_index] += weight
                    total += weight
                    # TODO: do my weights match Bradley's? i have a note i
                    # need to add them together but it looks like i already
                    # am?
            return weights / total

        def headloss_coefficients_from_model(
            model: wntr.network.WaterNetworkModel, sim_results: wntr.sim.SimulationResults
        ) -> (NDArray[float], NDArray[float]):
            resistance_coefficients = np.zeros(model.num_links)
            headloss_exponents = np.zeros(model.num_links)
            for link_index, (link_name, link) in enumerate(model.links()):
                R = 0
                n_exp = 0
                assert_msg = f"Link's link_type property doesn't match its type: "
                "link=\{link} link_type=\{link.link_type}"
                match link:
                    case wntr.network.Pipe() as pipe:
                        assert (pipe.link_type == "pipe", assert_msg)
                        match model.options.hydraulic.headloss:
                            case "H-W":
                                n_exp = 1.852
                                R = (10.67 * pipe.length) / (
                                    (pipe.roughness**n_exp) * (pipe.diameter**4.8704)
                                )
                            case "D-W", "C-M":
                                raise Exception(
                                    f"Support not yet available for headloss formula: "
                                    "\{model.options.hydraulic.headloss}"
                                )
                            case _:
                                raise Exception(
                                    f"Unknown headloss formula: "
                                    "\{model.options.hydraulic.headloss}"
                                )
                    case wntr.network.Valve() as valve:
                        assert (valve.link_type == "valve", assert_msg)
                        n_exp = 2
                        match valve:
                            case wntr.network.elements.PRValve() as prv:
                                # `Valve.minor_loss` isn't in public documentation but
                                # available in wntr source code.
                                minor_loss = prv.minor_loss
                            case wntr.network.elements.TCValve() as tcv:
                                minor_loss = sim_results.link["setting"][link_name].unique().item()
                                # minor_loss = tcv.minor_loss
                            case _:
                                raise Exception("no match")
                        R = (
                            8.0
                            * minor_loss
                            / (9.81 * (math.pi**2) * (valve.diameter) ** 4)
                        )
                    case wntr.network.Pump() as pump:
                        assert (pump.link_type == "pump", assert_msg)
                        raise Exception(
                            f"Support not yet available for \{pump.link_type}"
                        )
                    case _:
                        raise Exception(f"Unexpected link_type: \{link.link_type}")
                resistance_coefficients[link_index] = R
                headloss_exponents[link_index] = n_exp
            return (resistance_coefficients, headloss_exponents)

        # TODO: pass this in as a parmeter
        timesteps = [
            i
            for i in range(
                0,
                int(model.options.time.duration)
                + model.options.time.hydraulic_timestep,
                model.options.time.hydraulic_timestep,
            )
        ]
        timestep_count = len(timesteps)

        incidence_matrixes = IncidenceMatrices.from_model(model=model)

        # array indexed by PRV index. element is link index.
        # TODO: convert to numpy? str enum?
        # TODO: convert to A13
        prv_link_index_map = [model.link_name_list.index(prv_name) for prv_name in valve_model_map["prv_link"]]

        junction_elevations = [
            junction.elevation for (_, junction) in model.junctions()
        ]

        source_heads = simulation_results.node["head"][model.reservoir_name_list].T

        junction_weights = junction_weights_from_model(
            model=model, incidence_matrixes=incidence_matrixes
        )

        # model demand is in m^3/s and time horizon is a day.
        # EPANET models the outflow of reservoir nodes to the adjacent link as demand
        # (confirmed by analysing model in EPANET app). here we only care about
        # consumer demand so we'll remove the reservoir nodes.
        scaled_demands = simulation_results.node["demand"].drop(
            model.reservoir_name_list,
            axis = 1
        ).T
        (resistance_coefficients, headloss_exponents) = (
            headloss_coefficients_from_model(model=model, sim_results=simulation_results)
        )

        prv_headloss_initial_estimate = []
        for prv_name in valve_model_map["prv_link"]:
            link = model.get_link(prv_name)
            start_head = simulation_results.node["head"].T.loc[link.start_node_name]
            end_head = simulation_results.node["head"].T.loc[link.end_node_name]
            prv_headloss_initial_estimate.append(start_head - end_head)
        
        flows=simulation_results.link["flowrate"].T
        # for i, (link_name, link) in enumerate(model.links()):
        #     if link_name == "link_2299":
        #         print("here")
        #     if isinstance(link, wntr.network.Pipe):
        #         if simulation_results.link["status"][link_name].unique().item() == 0 and link.check_valve:
        #             flows.loc[link_name] = 1/1000

        initial_estimates = DecisionVariables(
            flows=flows,
            junction_heads=simulation_results.node["head"].T,
            prv_headloss=pd.DataFrame(prv_headloss_initial_estimate),
        )

        return cls(
            incidence_matrixes=incidence_matrixes,
            prv_link_index_map=prv_link_index_map,
            source_heads=source_heads,
            junction_elevations=junction_elevations,
            junction_weights=junction_weights,
            scaled_demands=scaled_demands,
            headloss_exponents=headloss_exponents,
            resistance_coefficients=resistance_coefficients,
            timestep_count=timestep_count,
            initial_estimates=initial_estimates,
            junction_uncertanties=junction_uncertanties,
        )
