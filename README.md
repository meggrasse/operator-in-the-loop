# Operator-in-the-Loop

Operator-in-the-Loop is a control optimization system for reducing leakage in water distribution networks. Technical components include a model calibration and simulation system, a variant of the control valve optimization problem (Wright et al., 2015) solved by IPOPT, and an interactive operator dashboard implemented using Dash.

It's designed to integrate operator insight in the control loop, including using operator-defined epistemic uncertainty as an optimization parameter. The dashboard also provides data visualizations to allow operators to make the most informed control decisions.

This software is based on research conducted to satisfy dissertation requirements for the Environmental Engineering MSc at Imperial College London. A short presentation on the research is available [here](https://www.linkedin.com/in/meggrasse/overlay/Position/2908353487/treasury/?profileId=ACoAABY2RfkBh8NtLYlYD8OYhGX3uWnP6WU1zx4). The full research paper can be made available on request.

## Running the app 🙅

Unfortunately, the app can't be run locally. It requires data that can't be shared publicly, including a mathematical model of the Bristol Water Field Lab (including topology and loading conditions) as well as past measurements from the sensor network.

## Operator Dashboard

![Demo](docs/demo.gif)

The interface is separated into 3 control modules:

- **Residual Analysis:** A sensor control map reporting metadata and the quality of readings available for each sensor, which informs operator trust in measured values. This is displayed alongside residual heatmaps, which express the difference between simulated and measured values at each site fitted with a sensor. These plots allow the operator to determine their epistemic uncertainty, or their estimate of the difference between simulated values and real-world values.
- **Control Decision:** Optimization results for the classic valve control problem and a buffered variant considering the inputted uncertainty are presented alongside the currently implemented profile. An average zone pressure (AZP: proxy for leakage) bar graph, pressure head distribution boxplot, and critical point plots allow the operator to weigh minimizing AZP with potential minimum pressure violations. Based on this analysis, the operator selects the profile to deploy.
- **Final Verification:** Time-based and classic flow modulation curves allow the operator to ensure the profile is safe and has the expected shape before deploying to the valves.

## Architecture

`DataModel` serves as a singleton referencing:

1. **Immutable data sources:** hydraulic model, sensor readings, device attributes, DMA boundaries, etc.
2. **Computed problem inputs:** calibrated boundary conditions and valve settings, loading conditions scaled via mass-balance, simulation results
3. **Optimized decision variables:** Written to the object once solving is complete.

Methods to compute data visualizations, update operator uncertainty, and run the optimization problem are available to the dashboard via the colloquially-named [api.py](src/operator_in_the_loop/api.py).

The front-end is written as a Dash app, using callbacks to update the DOM on operator input or when optimization results are ready.

## Limitations

- **Bristol Water Field Lab-specific:** Implementation is specific to BWFL model parameters as well as the network's specific conditions (e.g., DBVs on the same schedule as IVs, Stoke Lane PRV being out of service). The system also expects provided data sources to be shaped and labeled according to an arbitrary and undocumented schema.
- **Infeasibility:** Sometimes, the optimization problem won't be feasible. Operators are only able to tweak inputted uncertainty in these cases, and don't have control over solver tolerances, model values (e.g., loss coefficients) or solver starting points.
- **Only supports flow modulation profiles** rather than fixed-outlet profiles which may be a better fit for DMAs experiencing unique demand conditions (e.g., an industrial user that doesn't exercise a bimodal demand pattern).

## Next Steps

- **Download profiles:** Provide operators UI to download the selected flow modulation profile for upload to remote valves.
- **Better integration with live data:** Add support for capturing past sensor measurements via InfraDB2 directly into the system (rather than requiring they're uploaded separately as a data source).
- **Serve APIs and front-end separately:** Pave the way for reliability and horizontal scaling, multiple users, and ensuring the optimization solve and UI updates don't compete for resources in a single process.

## References

Wright, R., Abraham, E., Parpas, P. & Stoianov, I. (2015), ‘Control of water distribution networks with dynamic DMA topology using strictly feasible sequential convex programming’, Water Resources Research 51(12), 9925–9941. URL: [https://onlinelibrary.wiley.com/doi/abs/10.1002/2015WR017466](https://onlinelibrary.wiley.com/doi/abs/10.1002/2015WR017466)
