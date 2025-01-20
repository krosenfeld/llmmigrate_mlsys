
def get_results(ss, result_name):
    return ss.results[result_name]

def promotetoiterable(axs):
    if isinstance(axs, np.ndarray):
        axs = axs.flatten()
    if not sc.isiterable(axs):
        axs = [axs]
    return axs

def to_df(ss, sep='_'):
    """
    Export results as a Pandas dataframe. Available in newer starsim versions (ie, 2.0)
    Only saves 1D result arrays, discards the results from analyzers, unless they
    are 1D arrays.
    """
    if not ss.results_ready:  # pragma: no cover
        errormsg = 'Please run the sim before exporting the results'
        raise RuntimeError(errormsg)

    flat = ss.results.flatten(sep=sep)
    for arr in list(flat.keys()):
        if len(flat[arr].shape) > 1 or arr.startswith("monitor"):
            del flat[arr]
    df = sc.dataframe.from_dict(flat)
    return df

# Example usage:
ss = starsim.StarSim()  # Initialize starsim
result_name = "my_result"  # Replace with your result name
result = get_results(ss, result_name)

axs = ss.results["axes"]  # Replace with your axes data
axs_iterable = promotetoiterable(axs)

df = to_df(ss)  # Export results as a Pandas dataframe
