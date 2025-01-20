
import starsim as ss
import numpy as np
import scipy as sp
from scipy import stats as st

# ... (rest of the imports)

def get_result(sim, key):
    return sim.results[key]

def set_param(sim, key, value):
    setattr(sim.params, key, value)

def run_simulation(sim):
    sim.run()

def get_monitor(sim, monitor_name):
    return sim.monitors[monitor_name]

# ... (rest of the functions)

def to_df(sim, sep='_'):
    """
    Export results as a Pandas dataframe. Available in newer starsim versions (ie, 2.0)
    Only saves 1D result arrays, discards the results from analyzers, unless they
    are 1D arrays.
    """
    if not sim.results_ready:  # pragma: no cover
        errormsg = 'Please run the sim before exporting the results'
        raise RuntimeError(errormsg)

    flat = sim.results.flatten(sep=sep)
    for arr in list(flat.keys()):
        if len(flat[arr].shape) > 1 or arr.startswith("monitor"):
            del flat[arr]
    df = sp.dataframe.from_dict(flat)
    return df

# ... (rest of the functions)

def promotetoiterable(axs):
    if isinstance(axs, np.ndarray):
        axs = axs.flatten()
    if not sp.isiterable(axs):
        axs = [axs]
    return axs
