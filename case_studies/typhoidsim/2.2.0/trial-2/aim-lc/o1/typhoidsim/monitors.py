"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzer, because they need to be
executed during a specific part of the simulation workflow.

In practical terms, they're used for data collection and processing (e.g.,
aggregating counts by age/sex) without changing anything in the sim itself.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


__all__ = [
    "Monitor",
    "HistogramsByAgeSexMonitor",
    "StatesConsistencyMonitor",
]


# ------------------------------------------------------------------
# Simple message for unimplemented methods
sorry_mssg = "Method not implemented."


# ------------------------------------------------------------------
# Standalone utility functions to remove external dependencies
# ------------------------------------------------------------------

def generate_age_bin_labels(age_bins):
    """
    Generate labels for each age bin, e.g. [0, 1, 5] -> ['[0,1)', '[1,5)'].
    """
    labels = []
    for idx in range(len(age_bins) - 1):
        lower = age_bins[idx]
        upper = age_bins[idx + 1]
        labels.append(f"[{lower},{upper})")
    return labels


def get_attr_vals(sim, path, attrname):
    """
    Retrieve the values for a given attribute from a sim, following the
    path provided, e.g. ("diseases", "typhoid") => sim.diseases["typhoid"];
    path = ("people",) => sim.people.

    If attrname is e.g. 'infected', the returned object is typically
    a starsim Arr or other data structure.
    """
    # If path refers to sim.people
    if len(path) == 1 and path[0] == "people":
        container = sim.people

    # If path refers to e.g. sim.diseases["typhoid"]
    elif len(path) == 2 and path[0] == "diseases":
        container = sim.diseases[path[1]]

    # Generic fallback for other container types
    else:
        # Recursively walk the path
        container = sim
        for p in path:
            # Could be either a dict-like or an attribute
            if isinstance(container, dict):
                container = container[p]
            else:
                container = getattr(container, p)

    # Finally, retrieve the actual attribute
    return getattr(container, attrname)


# ------------------------------------------------------------------
# Base class
# ------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for passive measurement / observation processes that
    do not modify the simulation.

    Args:
        period (float): optional time interval to sample, etc.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(sorry_mssg)

    def to_df(self):
        raise NotImplementedError(sorry_mssg)


# ------------------------------------------------------------------
# Monitor for histograms by age/sex
# ------------------------------------------------------------------

class HistogramsByAgeSexMonitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, the class bin-aggregates states (like "susceptible", "infected",
    etc.) by age group. If scale factors are provided, they can scale each count
    to account for e.g. incomplete detection. The final results are stored in
    starsim's results object.

    Args:
        age_bins (array): one-dimensional array of bin edges for age
        age_bin_labels (list): optional custom labels for each bin
        to_record (dict): dictionary describing which states to record; e.g.
            dict( infected=dict(path=("diseases", "typhoid")) )
        record_from (float): starting time (in sim units, e.g. year) to record
        record_until (float): ending time (in sim units) to record
        aggregate_sex (bool): if True, combine both sexes into a single dimension
        aggregate_time (str): allowed: "mean", "sum", "subsample", etc. If None,
            record every timestep. If "mean", then data are aggregated in time
            intervals.
        scaling (float): scale factor for each count (e.g., to reflect incomplete detection)
        resampling_period (float): if using time aggregation, the period to use
        name (str): monitor name
    """

    def __init__(
        self,
        age_bins=None,
        age_bin_labels=None,
        to_record=None,
        record_from=None,
        record_until=None,
        aggregate_sex=False,
        aggregate_time=None,
        scaling=1.0,
        resampling_period=None,
        name=None
    ):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        self.ti = 0  # Timestep index for recording

        # Attributes set during init
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None

        # For storing intermediate (stock) results and final results
        self.stocks = ss.Results(self.name)

        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self._set_observation_interval(sim)
        self._setup_aggregation(sim)

        # Prepare or guess the states to record
        if self.to_record is None:
            # By default, record a small selection of states
            # (can be replaced with custom states).
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
                "alive"
            ]
            self.to_record = {}
            for st in states_of_interest:
                # e.g. to_record[ 'infected' ] = dict(path=('diseases','typhoid'))
                # or to_record['alive'] = dict(path=('people',))
                if st == "alive":
                    self.to_record[st] = dict(path=("people",))
                else:
                    self.to_record[st] = dict(path=("diseases", "typhoid"))

        # The result objects need to exist prior to sim run
        self._create_result_objects()

        # Configure how we record
        self._configure_recording_functions()
        return

    def _set_observation_interval(self, sim):
        """
        Decide the correct endpoints of the observation period recorded by this monitor,
        in case the user didn't supply them. Must be done prior to starting to record data.
        """
        # Fill in if missing
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, sim.pars.start)
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = min(self.record_until, sim.pars.stop)
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _setup_aggregation(self, sim):
        """
        Determine how time is aggregated (or not).
        """
        # Default aggregator dictionary
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }

        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            # No time aggregation
            self.monitor_step = 1
            self.monitor_period = sim.dt

        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Distinguish "subsample" vs aggregator
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._sample_each_interval
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            # We'll keep "stock" values at each sim dt, then aggregate
            self.sample = self._sample_for_aggregation
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.dt)
            )

        # Age bin setup
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {
            lbl: idx for idx, lbl in enumerate(self.age_bin_labels)
        }
        self.age_bin_centers = 0.5 * (self.age_bins[:-1] + self.age_bins[1:])
        return

    def _create_result_objects(self):
        """
        Create the intermediate "stock" result arrays (per-step) and the final
        public results arrays (aggregated or not), in self.stocks and self.results.
        """
        # We'll store final results in self.results, and intermediate in self.stocks.
        # The possible sexes are either just "b" or "f" and "m".
        sexes = ["b"] if self.aggregate_sex else ["f", "m"]

        # For each state in to_record, define a short name in the final results
        # plus an intermediate storage array in self.stocks
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname} because 'path' is missing in to_record."
                )

            # Set the dtype if provided, else float
            arr_dtype = specs.get("dtype", float)

            # Turn e.g. "ti_*" into "new_*" if it starts with "ti_"
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            # Provide a label for the plot, etc.
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # Create the result arrays
            # In self.stocks, we have shape = (stock_ntpts, nags)
            # In self.results, we have shape = (ntpts, nags)
            for sex in sexes:
                # Intermediate
                self.stocks += [
                    ss.Result(
                        name=f"{sex}_{attrlbl}",
                        module=self.name,
                        shape=(self.stock_ntpts, self.nags),
                        dtype=arr_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    )
                ]
                # Final
                self.results += [
                    ss.Result(
                        name=f"{sex}_{attrlbl}",
                        module=self.name,
                        shape=(self.ntpts, self.nags),
                        dtype=arr_dtype,
                        scale=True,  # Usually these are "counts" that scale with population
                        label=f"{sex}_{reslbl}",
                    )
                ]

        # Add a yearvec to the final results
        self.results += [
            ss.Result(
                name="yearvec",
                module=self.name,
                shape=(self.ntpts,),
                dtype=float,
                scale=False,
                label="Calendar time",
            )
        ]
        return

    def _configure_recording_functions(self):
        """
        Decide which function to call at each step to record data
        (whether we store female+males separately or aggregated).
        """
        if self.aggregate_sex:
            self.record = self._record_both_sexes_combined
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_female_and_male
            self._apply = self._apply_sexes_separately
        return

    # ----------------------------------------------------------------
    # Internal record calls
    # ----------------------------------------------------------------

    def _record_female_and_male(self, f_vals, m_vals, stock_name):
        """
        Store female and male values in self.stocks.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_both_sexes_combined(self, b_vals, stock_name):
        """
        Store aggregated (both sexes) values in self.stocks.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    # ----------------------------------------------------------------
    # Sampling methods
    # ----------------------------------------------------------------

    def _sample_each_interval(self, sim):
        """
        If we're sampling exactly once for each timepoint in yearvec,
        record only when sim.ti % monitor_step == 0.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _sample_for_aggregation(self, sim):
        """
        For aggregated sampling, record every dt, then aggregate after
        the run is done in finalize_results().
        """
        self._apply(sim)
        self.ti += 1
        return

    # ----------------------------------------------------------------
    # Implementation for how sexes are recorded
    # ----------------------------------------------------------------

    def _apply_sexes_separately(self, sim):
        """
        For each attribute, partition into female, male, then bin by age,
        store in self.stocks.
        """
        ti = sim.ti
        living = sim.people.alive
        living_males = sim.people.male & living
        living_females = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # "ti_infected" means the time index that infection started
                # e.g. infected if vals == sim.ti
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # typical boolean array, e.g. sim.diseases.myDisease.infected
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        For each attribute, combine female+male, then bin by age, store in self.stocks.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living).uids
            else:
                b_uids = (vals & living).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def apply(self, sim):
        """
        Called on each timestep by the sim if the monitor is present
        in sim.analyzers.
        """
        # Only record if we are within the observation window
        if sim.t.now("year") >= self.record_from and (sim.t.now("year") <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Aggregate results in time if needed, then store in self.results
        for permanent access. Called automatically by sim at finalize().
        """
        if self.agg_func is not None:
            # We'll need to apply aggregator for each stock array
            for stock_name in self.stocks.keys():
                # The "stock" array has shape (stock_ntpts, nags)
                # We want to produce shape (ntpts, nags)
                stock_arr = self.stocks[stock_name][:]
                out_arr = self._aggregate_in_time(stock_arr)
                self.results[stock_name][:] = out_arr
        else:
            # No aggregator, just copy
            for stock_name in self.stocks.keys():
                self.results[stock_name][:] = self.stocks[stock_name][:]

        # Store the time vector
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def _aggregate_in_time(self, vals):
        """
        For "mean", "sum", etc. we need to reshape and reduce along axis=1.
        """
        remainder = self.stock_ntpts % self.monitor_step
        main_length = self.stock_ntpts - remainder

        # Reshape the main portion
        reshaped_data = vals[:main_length].reshape(-1, self.monitor_step, self.nags)
        aggregated_main = self.agg_func(reshaped_data, axis=1)

        # If there's leftover remainder
        if remainder != 0:
            leftover = vals[-remainder:]
            aggregated_remainder = self.agg_func(leftover, axis=0)  # shape (nags,)
            aggregated = np.vstack([aggregated_main, aggregated_remainder[None, :]])
            return aggregated
        else:
            return aggregated_main

    def to_df(self):
        """
        Convert final results into a DataFrame with columns:
        [label, x, age_bin_lb, age_bin_ub, age_bin_label, year]
        """
        self._check_results_ready()
        dfs = []

        # We'll need the time vector
        yearvec = self.results["yearvec"][:]

        # Convert each result to a dataframe
        for res_key, arr in self.results.items():
            if res_key == "yearvec":
                continue  # skip the time vector itself

            shape = arr.shape  # e.g. (ntpts, nags)
            if len(shape) != 2:
                # Skip non-2D arrays
                continue

            for ab_idx in range(shape[1]):
                data_dict = {
                    "label": res_key,
                    "x": arr[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": yearvec,
                }
                dfs.append(pd.DataFrame(data_dict))
        if len(dfs):
            return pd.concat(dfs, axis=0)
        else:
            return pd.DataFrame()

    def plot(self, key=None, t_index=None, fig=None, style="fancy", fig_kw=None, plot_kw=None):
        """
        Plot selected results from the final monitor arrays as bar plots
        at one or more time indices.

        Args:
            key (str): if provided, only plot result arrays whose names start with key
            t_index (int/list): which time indices to plot (default: random subset)
            fig (Figure): plot on an existing figure
            style (str): plotting style
            fig_kw (dict): figure creation keywords
            plot_kw (dict): bar plot style keywords
        """
        self._check_results_ready()
        fig_kw = sc.mergedicts(dict(figsize=(8, 6)), fig_kw)
        plot_kw = sc.mergedicts(dict(alpha=0.2, edgecolor="white"), plot_kw)

        # Flatten excludes "yearvec" by default, so let's do a copy
        flat = self.results.flatten()
        flat.pop("yearvec", None)

        # Optionally filter by key
        if key is not None:
            flat = {k: v for (k, v) in flat.items() if k.startswith(key)}

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        fig_kw["figsize"] = default_figsize * figsize_factor

        # Time vector
        yearvec = self.results["yearvec"][:]
        if t_index is None:
            # If user doesn't specify which times, pick a few random
            store_len = len(yearvec)
            pick = min(store_len, 5)
            t_index = np.sort(np.random.choice(store_len, pick, replace=False))
        t_index = sc.promotetolist(t_index)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), **fig_kw, make=True)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            axs = sc.promotetolist(axs)

            for ax, (this_key, res) in zip(axs, flat.items()):
                for tidx in t_index:
                    barvals = res[tidx, :]  # shape (nags,)
                    ax.bar(
                        np.arange(self.nags),
                        barvals,
                        label=f"t={yearvec[tidx]:0.2f}",
                        **plot_kw,
                    )
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_title(res.label if res.label else this_key)
                ax.set_xlabel("Age (years)")
                ax.legend()
            sc.figlayout(fig=fig)

        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style="fancy", fig_kw=None, plot_kw=None):
        """
        Plot a "waterfall" style figure to show how the distribution over age evolves over time.

        For each selected result array (matching key), we pick up to max_timepoints steps
        and show stacked or overlain distributions.

        Args:
            key (str): if provided, only match result keys that start with this
            max_timepoints (int): limit how many timesteps to show
            fig (Figure): plot to an existing figure
            style (str): matplotlib style
            fig_kw (dict): figure creation kw
            plot_kw (dict): e.g. dict(lw=2, y_scaling=0.9)
        """
        self._check_results_ready()

        if fig_kw is None:
            fig_kw = {}
        if plot_kw is None:
            plot_kw = {}

        y_scaling = plot_kw.pop("y_scaling", 0.9)  # how far to shift each step

        # Flatten and skip the yearvec
        flat = self.results.flatten()
        flat.pop("yearvec", None)
        if key:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        # Figure arrangement
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        fig_kw["figsize"] = default_figsize * figsize_factor

        # Time limit
        if self.ntpts <= max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = list(axs.flatten())
                else:
                    axs = [axs]
            else:
                axs = fig.axes
            axs = sc.promotetolist(axs)

            yearvec = self.results["yearvec"][:]
            for ax, (this_key, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :].astype(float)
                    shift_val = float(idx) * y_scaling
                    # A pseudo "density" approach
                    # Just scale or shape as desired
                    data_ti_scaled = data_ti / data_ti.max() if data_ti.sum() > 0 else data_ti

                    # The final "waterfall offset"
                    offset = data_ti_scaled + shift_val

                    ax.fill_between(
                        self.age_bin_centers,
                        shift_val,
                        offset,
                        alpha=0.3,
                        color="#2f72de"
                    )
                    ax.plot(self.age_bin_centers, offset, color="k", alpha=0.7)
                    # Optionally a bar for direct reference
                    ax.bar(self.age_bin_centers, data_ti_scaled, bottom=shift_val, width=1.0*(self.age_bins[1]-self.age_bins[0])*0.7, color="#2f72de", alpha=0.25)

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                # label the y-axis with times
                these_yticks = [idx * y_scaling for idx in range(len(t_indices))]
                these_ylabels = [f"{yearvec[ti]:0.2f}" for ti in t_indices]
                ax.set_yticks(these_yticks)
                ax.set_yticklabels(these_ylabels)
                ax.set_ylabel("Time (year)")

                ax.set_title(res.label if res.label else this_key)
            sc.figlayout(fig=fig)

        return fig


# ------------------------------------------------------------------
# A trivial states-consistency checker
# ------------------------------------------------------------------

class StatesConsistencyMonitor(Monitor):
    """
    Example monitor that checks certain states that should be exclusive, etc.

    Useful as an example or for debugging.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def apply(self, sim):
        """
        Example: check that certain disease states are mutually exclusive, etc.
        If not, raise an exception or mark self.success = False.
        """
        # Example only: assume a "typhoid" disease with booleans for different states
        # We'll do a small set of checks to illustrate the logic.

        # Suppose sim.diseases["typhoid"] has these states
        try:
            typhoid = sim.diseases["typhoid"]
        except KeyError:
            # Not a real error, user might not have "typhoid" disease
            return

        # For demonstration, define some basic conditions
        # e.g., unexposed, susceptible, infected, recovered, etc.:
        # Each is a boolean array
        unexposed = getattr(typhoid, "unexposed", None)
        susceptible = getattr(typhoid, "susceptible", None)
        infected = getattr(typhoid, "infected", None)
        recovered = getattr(typhoid, "recovered", None)
        # etc.

        # If any are missing, skip
        if any(x is None for x in [unexposed, susceptible, infected, recovered]):
            return

        # Check some mutual exclusivity
        # (This logic is just an example; adapt to your disease states.)
        # 1) unexposed & infected -> not allowed
        if (unexposed & infected).any():
            raise ValueError("States unexposed & infected overlap, not mutually exclusive.")

        # 2) susceptible & infected -> not allowed
        if (susceptible & infected).any():
            raise ValueError("States susceptible & infected overlap, not mutually exclusive.")

        # 3) unexposed | susceptible | infected | recovered -> collectively exhaustive?
        #   i.e., at least for living agents
        living = sim.people.alive
        covered = (unexposed | susceptible | infected | recovered | ~living)
        if not covered.all():
            # Some agent is missing from these states
            raise ValueError("States are not collectively exhaustive (some agent is missing).")

        return

    def plot(self):
        # Not implemented
        raise NotImplementedError(sorry_mssg)

    def to_df(self):
        # Not implemented
        raise NotImplementedError(sorry_mssg)

    def update_results(self, sim):
        """
        Optional: If you want your monitor to store data at each timestep, you
        can implement update_results() which is called automatically by the sim.
        """
        self.apply(sim)
        return

    def finalize_results(self):
        """
        Called at the end of the simulation if needed.
        """
        super().finalize_results()
        return


__all__ += ["histograms_by_age_sex_monitor", "states_consistency_monitor"]  # For backward compatibility
histograms_by_age_sex_monitor = HistogramsByAgeSexMonitor
states_consistency_monitor = StatesConsistencyMonitor