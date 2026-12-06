# Operator-in-the-Loop

This Python package directs operator control to achieve minimal average zone pressure (AZP) of domestic metered areas (DMAs). It generates flow modulation curves for operator control based on a network model and real-time flow/pressure sensor readings.

Its implementation is currently bespoke to the Bristol Water Field Lab (BWFL).

## Requirements

### Python
- Python 3.13+

### InfraDB2
- An `.infradb2.toml` file saved in the home directory with an `infradb2` identity name. Please see the [InfraDB2 quickstart guide](https://data102.infrasense.net/~asher/doctest/quickstart_python.html) for more information.
- Access to the [InfraDB2 GitHub repo](https://github.com/infrasenselabs/infradb2_access).
- Access to the Imperial network (via campus Wi-Fi or Unified Access via [ZScalar](https://www.imperial.ac.uk/admin-services/ict/self-service/connect-communicate/remote-access/unified-access/)).

### Dependency Installation

1. Point your browser at the [InfraDB2 release](https://github.com/infrasenselabs/infradb2_access/releases/download/alpha_v0.5.0/infradb2-0.3.0-py3-none-any.whl) to download the pre-built package. Move the downloaded `.whl` file to the `dependency-wheels/` directory in this repo.
2. On Apple Silicon, run the following from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install dependency-wheels/* --no-deps
python3 -m pip install .
PY_VERS=$(python3 -c "import sys; print(f'python{sys.version_info.major}.{sys.version_info.minor}')"); codesign -f -s - .venv/lib/$PY_VERS/site-packages/wntr/epanet/libepanet/darwin-arm/libepanet2.dylib
```

The `codesign` command can be ignored once [wntr/#498](https://github.com/USEPA/WNTR/pull/498) is included in a release.

## Running the App

Run the following from the repository root (with the venv active and `.env` configured):

```
python3 -m operator_in_the_loop_ui
```

Then open the URL printed in the terminal (default `http://127.0.0.1:8050`).

This launches a Dash app composed of 3 modules:

1. **Residual Analysis:** Analyze presented *Sensor Status Maps* and *Residual Heat-Maps* to input Head Uncertainty for each DMA.
2. **Control Decision:** Analyze the *Pressure Boxplots* and *Critical Point Violations* to select the best profile for the network.
3. **Final Verification:** *Time-based* and *Flow Modulation* plots for each pressure reducing valve (PRV), for final sanity checks. Downlaoding the presented modulation profile is not yet implemented.
