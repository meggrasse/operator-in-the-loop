from dataclasses import dataclass
import datetime as dt
from enum import Enum
import json
import math
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition
from pathlib import Path
import scipy.sparse as sp
from typing import Any, Dict, List, Optional, NewType
import wntr

import matplotlib as mpl
import matplotlib.pyplot as plt

import seaborn as sns
import seaborn.objects as so

from .optimization_types import IncidenceMatrices, DecisionVariables, OptimizationParameters


def optimize(
    parameters: OptimizationParameters,
    junction_uncertainties: NDArray[np.float_] | None = None,
) -> (DecisionVariables, float):
    """Runs an optimization problem parameterized with the provided arguments
    to yield values for flow (q), junction heads (h), and headloss of pressure-
    reducing valves (eta) to minimize average zone pressure (AZP).

    :returns: Values of the decision variables resulting from solving the
    optimization problem.
    """

    # we consider the max. value of all of the reservoirs over all the
    # timestamps the upper limit on junction head.
    max_source_head = np.max(parameters.source_heads)

    A12 = parameters.incidence_matrixes.A12
    A10 = parameters.incidence_matrixes.A10
    nt = parameters.timestep_count

    def junction_head_decision_variable_bounds(_, i, t):
        elevation = parameters.junction_elevations[i]
        minimum_service_pressure = 0.0
        if junction_uncertainties is not None:
            minimum_service_pressure = junction_uncertainties[i]
        if parameters.scaled_demands.iloc[i, t] <= 0:
            # if there's no demand at the junction, we only need to maintain a
            # 5m pressure head to avoid degradation of water quality.
            minimum_service_pressure += 5
        else:
            # if there's is demand at the junction, we maintain a 15m pressure
            # head to meet demand.
            minimum_service_pressure += 15
        return (elevation + minimum_service_pressure, max_source_head)

    def link_flow_decision_variable_bounds(_, j, t):
        if j in parameters.prv_link_index_map:
            return (0, 100)
        else:
            return (-100, 100)

    def valve_outlet_pressure_decision_variable_bounds(_, n, t):
        j = parameters.prv_link_index_map[n]
        # extract first element as `numpy.where` returns a tuple of arrays
        # corresponding to each axis, even though our input is only 1D.
        out_index = A12[j].indices[np.where(A12[j].data == -1)[0].item()]
        in_index = A12[j].indices[np.where(A12[j].data == 1)[0].item()]
        out_head_max = junction_head_decision_variable_bounds(_, out_index, t)[1]
        in_head_min = junction_head_decision_variable_bounds(_, in_index, t)[0]
        # we set min. bound to 0 for both `q` (at PRVs) and `eta` to enforce
        # that they are in the same direction.
        return (
            0,
            max(out_head_max - in_head_min, 0), # terminology switched as flows from out node to in node.
        )

    model = pyo.ConcreteModel()

    assert A12.shape[0] == A10.shape[0]
    link_count = A12.shape[0]
    junction_count = A12.shape[1]
    source_count = A10.shape[1]
    prv_count = len(parameters.prv_link_index_map)

    model.I = pyo.RangeSet(0, junction_count - 1)
    model.J = pyo.RangeSet(0, link_count - 1)
    model.S = pyo.RangeSet(0, source_count - 1)
    model.N = pyo.RangeSet(0, prv_count - 1)
    model.T = pyo.RangeSet(0, nt - 1)

    model.h = pyo.Var(
        model.I,
        model.T,
        bounds=junction_head_decision_variable_bounds,
        initialize=lambda _, i, t: parameters.initial_estimates.junction_heads.iloc[
            i, t
        ],
    )
    model.q = pyo.Var(
        model.J,
        model.T,
        bounds=link_flow_decision_variable_bounds,
        initialize=lambda _, j, t: parameters.initial_estimates.flows.iloc[j, t],
    )
    model.eta = pyo.Var(
        model.N,
        model.T,
        bounds=valve_outlet_pressure_decision_variable_bounds,
        initialize=lambda _, n, t: parameters.initial_estimates.prv_headloss.iloc[n, t],
    )

    # we include an epsilon to avoid division by zero when the solver evaluates
    # the derivative of `q^(n-1)`.
    epsilon = 1e-6

    def energy_conservation_constraint(model, j, t):
        return (
            parameters.resistance_coefficients[j]
            * model.q[j, t]
            * ((abs(model.q[j, t]) + epsilon) ** (parameters.headloss_exponents[j] - 1))
            + sum(A12[j, i] * model.h[i, t] for i in A12[j].indices)
            + sum(
                A10[j, s] * parameters.source_heads.iloc[s, t] for s in A10[j].indices
            )
            + sum(
                model.eta[n, t]
                for n in model.N
                if parameters.prv_link_index_map[n] == j
            )
            == 0
        )

    # precompute a Compressed Sparse Row junction-link matrix for fast access.
    A21 = sp.csr_matrix(A12.T)

    def mass_conservation_constraint(model, i, t):
        return (
            sum(A21[i, j] * model.q[j, t] for j in A21[i].indices)
            == parameters.scaled_demands.iloc[i, t]
        )

    def fixed_outlet_pressure_constraint(model, n, t):
        if n == 1:
            j = parameters.prv_link_index_map[n]
            in_index = A12[j].indices[np.where(A12[j].data == 1)[0].item()]
            return model.h[in_index, t] == parameters.initial_estimates.junction_heads.iloc[in_index, t]
        else:
            return pyo.Constraint.Skip

    model.energy_conservation = pyo.Constraint(
        model.J, model.T, rule=energy_conservation_constraint
    )

    model.mass_conservation = pyo.Constraint(
        model.I, model.T, rule=mass_conservation_constraint
    )

    model.fixed_outlet_pressure_constraint = pyo.Constraint(
        model.N,
        model.T,
        rule=fixed_outlet_pressure_constraint
    )

    def objective(model):
        return (1 / nt) * sum(
            parameters.junction_weights[i]
            * (model.h[i, t] - parameters.junction_elevations[i])
            for i in model.I
            for t in model.T
        )

    model.OBJ = pyo.Objective(rule=objective)

    solver = pyo.SolverFactory("ipopt")
    solver.options["tol"] = 1e-3
    solver.options["max_iter"] = 1000
    solver.options["print_level"] = 5
    solver.options["mu_strategy"] = "adaptive"
    solver.options["mu_oracle"] = "quality-function"
    solver.options["warm_start_init_point"] = "yes"

    AZP_initial = pyo.value(model.OBJ)
    try:
        results = solver.solve(model, tee=True)
    except Exception as exc:
        raise RuntimeError("Optimization failed") from exc
    AZP_final = pyo.value(model.OBJ)

    q = np.zeros((link_count, nt))
    for index_set, data in model.q.items():
        q[index_set] = pyo.value(data)

    h = np.zeros((junction_count, nt))
    for index_set, data in model.h.items():
        h[index_set] = pyo.value(data)

    eta = np.zeros((prv_count, nt))
    for index_set, data in model.eta.items():
        eta[index_set] = pyo.value(data)

    return (
        DecisionVariables(flows=q, junction_heads=h, prv_headloss=eta),
        AZP_initial,
        AZP_final,
    )
