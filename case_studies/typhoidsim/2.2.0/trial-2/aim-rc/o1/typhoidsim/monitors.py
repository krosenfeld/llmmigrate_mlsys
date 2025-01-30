Below is a refactored version of your code so that it relies solely on starsim, retaining the style, functionality, and structure of the original. References to external libraries such as "typhoidsim" have been replaced with local helper functions or removed. Please note that if your simulation defines a disease named “typhoid,” this code expects sim.diseases.typhoid to exist. Otherwise, adjust disease or attribute references as appropriate for your model.

--------------------------------------------------------------------------------
# monitors.py
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers because they need to be
executed in a specific part of the simulation workflow.

This module demonstrates an example of "monitors": code that collects
and records information about a simulation without altering it.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


# --- Local helper functions (replaces some 'tyu.*' calls) ---
def generate_age_bin_labels(bins):
    """
    Given an array of bin edges, generate labels like "0-5", "5-10", etc.
    for use in histograms.
    """
    labels = []
    for i in range(len(bins) - 1):
        labels.append(f"{bins[i]}-{bins[i+1]}")
    return labels


def get_attribute_values(sim, path, attrname):
    """
    Given a tuple path (e.g. ("diseases", "typhoid")) and an attribute name
    (e.g. "infected"), retrieve that attribute from the sim.

    For example:
       path=("diseases","typhoid"), attrname="infected"
       means sim.diseases.typhoid.infected
    """
    obj = sim
    for p in path:
        obj = getattr(obj, p)
    return getattr(obj, attrname)


# --- Base Monitor class ---
class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes (a "monitor"),
    storing or analyzing simulation data without modifying it.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("Plotting not implemented for this monitor.")

    def to_df(self):
        raise NotImplementedError("Exporting to DataFrame not implemented for this monitor.")


# --- Example monitor: histograms_by_age_sex_monitor ---
class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    This monitor can optionally aggregate time (e.g. summation or
    averaging over multiple timesteps), and either keep sexes separate
    or aggregate them together.

    Args:
        age_bins (array): array defining age bin edges
        age_bin_labels (list): optional list of labels for each bin
        to_record (dict): dictionary of {attrname: {path:(...), label:..., dtype:...}}
            by default e.g. to_record["infected"] -> {path=("diseases","typhoid")}
        record_from (float): the year from which to start recording
        record_until (float): the year until which to record
        aggregate_sex (bool): if True, aggregate both sexes into one record; else keep separate
        aggregate_time (str): one of "mean", "min", "max", "median", "sum", or "subsample"
        scaling (float): multiply all hist counts by this factor
        resampling_period (float): how often to sample, if aggregate_time is used
        name (str): optional name of this monitor
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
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

        # For internal tracking
        self.ti = 0
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        # For the results
        self.stocks = ss.Results(self.name)
        self.attrname_to_stockname = dict()
        self.agg_func = None
        self.sample = None  # sampling function
        self._apply = None  # apply function
        self.stock_ntpts = None

        return

    def init_pre(self, sim):
        """
        Initialize before the simulation starts, e.g. set up arrays and storage.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Decide on the time aggregation approach
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.agg_func = aggregation_functions[self.aggregate_time]
            if self.aggregate_time in ["mean", "min", "max", "median", "sum"]:
                self.monitor_step = round(self.resampling_period / sim.pars.dt)
                self.monitor_period = self.resampling_period
            else:
                # "subsample" or None => sample each step
                self.monitor_step = 1
                self.monitor_period = sim.pars.dt
        else:
            # No recognized aggregation mode => sample each step
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt

        # Build a yearvec array from record_from to record_until with spacing=monitor_period
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # If "subsample" or no aggregator => record each time we step
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            # aggregator => store data at each sim step, then reduce
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # store on each dt from record_from to record_until
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        # Number of age groups
        self.nags = len(self.age_bins) - 1

        # If user doesn't provide bin names, create them
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)

        # Build a mapping from age bin label => column index
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Define default states to record if none are provided
        # "path" is a tuple of attributes to traverse, e.g. ("people",) => sim.people
        # or ("diseases","typhoid") => sim.diseases.typhoid
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            self.to_record = {}
            for s in states_of_interest:
                self.to_record[s] = dict(path=("diseases", "typhoid"))
            self.to_record["alive"] = dict(path=("people",))

        # Pre-define stock arrays for each attribute
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname}: missing 'path' in to_record specification.")

            # If attribute name starts with "ti_", treat it as "new_{state}"
            # else it's e.g. "n_{state}"
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            # Could override label via specs["label"], else just use attrlbl
            reslbl = specs.get("label", attrlbl)
            # Map from attribute => its "stock name" in the raw recordings
            self.attrname_to_stockname[attrname] = attrlbl

            # Build separate or aggregated sex?
            if self.aggregate_sex:
                sexes = ["b"]  # "both"
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                # stocks: store all timepoints prior to aggregator
                self.stocks += [
                    ss.Result(name=self.name,
                              label=f"{sex}_{reslbl}",
                              shape=(self.stock_ntpts, self.nags),
                              scale=False,
                              dtype=float),
                ]
                # final results: aggregator or trivial assignment
                self.results += [
                    ss.Result(name=self.name,
                              label=f"{sex}_{reslbl}",
                              shape=(self.ntpts, self.nags),
                              scale=True,
                              dtype=float),
                ]

        # Also store the final "yearvec" to align with aggregator result
        self.results += [
            ss.Result(name=self.name,
                      label=f"yearvec",
                      shape=(self.ntpts,),
                      scale=False,
                      dtype=float)
        ]

        # Set up how to record: separate sexes or aggregated
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Decide which function to call each time we record. """
        if self.aggregate_sex:
            self.record = self._record_both
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Ensure the observation range does not exceed the sim's actual time range.
        """
        start_year = self.record_from
        stop_year = self.record_until

        if start_year is None and stop_year is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif start_year is None and stop_year is not None:
            start_year = sim.pars.start
            if stop_year > sim.pars.stop:
                stop_year = sim.pars.stop
        elif start_year is not None and stop_year is None:
            stop_year = sim.pars.stop
            if start_year < sim.pars.start:
                start_year = sim.pars.start

        # update final record_from and record_until
        self.record_from = start_year
        self.record_until = stop_year
        return

    # --- Recording functions ---
    def _record_fm(self, f_vals, m_vals, stock_name):
        """ Record female and male hist arrays separately. """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_both(self, b_vals, stock_name):
        """ Record aggregated sexes in a single array. """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Called on each time iteration to update female & male arrays.
        """
        ti = sim.ti
        living_folks = sim.people.alive
        males = sim.people.male & living_folks
        femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attribute_values(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # we record "new" if the time index matches
                f_uids = ((vals == ti) & femal).uids
                m_uids = ((vals == ti) & males).uids
            else:
                # we record "current" if boolean
                f_uids = (vals & femal).uids
                m_uids = (vals & males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids],
                                                 bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids],
                                                 bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Called on each time iteration if sexes are aggregated.
        """
        ti = sim.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attribute_values(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids],
                                                 bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    # --- Sampling hooks ---
    def _default_sampling(self, sim):
        """
        Subsampling or single-step approach.
        Record only if we are at a valid time index (e.g. no aggregator).
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Always record data, then aggregate later.
        """
        self._apply(sim)
        self.ti += 1
        return

    # --- Aggregation code (applied during finalize) ---
    def aggregate(self, vals):
        """
        Aggregate values across time, if needed.

        Args:
            vals (ndarray): shape=(stock_ntpts, nags) raw data.

        Returns:
            aggregated (ndarray): shape=(ntpts, nags)
        """
        if self.aggregate_time is None or self.agg_func is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        # skip leftover steps if not multiple
        main_n = self.stock_ntpts - remainder

        reshaped_data = vals[:main_n].reshape(-1, self.monitor_step, self.nags)
        downsampled_main = self.agg_func(reshaped_data, axis=1)
        if remainder == 0:
            return downsampled_main
        else:
            # handle leftover partial chunk
            leftover = vals[-remainder:]
            leftover_agg = self.agg_func(leftover, axis=0)
            return np.vstack((downsampled_main, leftover_agg[None, :]))

    # --- Analyzer interface ---
    def apply(self, sim):
        """
        Called every time step; record data only if sim.year in the observation window.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """ After the sim finishes, apply aggregator and store final results. """
        for stock_name in self.stocks:
            out = self.aggregate(self.stocks[stock_name][:])
            self.results[stock_name][:] = out
        self.results["yearvec"][:] = self.yearvec

        super().finalize_results()
        return

    def to_df(self):
        """
        Transform monitor results to a pandas DataFrame, one row per
        (time, agebin), with columns for each recorded attribute.
        """
        df_list = []
        yearvec = None
        # Gather yearvec:
        if "yearvec" in self.results:
            yearvec = self.results["yearvec"][:]

        # Flatten each result
        for label, arr in self.results.items():
            if label == "yearvec":
                continue
            shape = arr.values.shape
            if len(shape) != 2:
                continue
            # shape: (ntpts, nags)
            for t_index in range(shape[0]):
                for age_idx in range(shape[1]):
                    row = dict(
                        measure=label,
                        time_index=t_index,
                        age_bin_lb=self.age_bins[age_idx],
                        age_bin_ub=self.age_bins[age_idx + 1],
                        age_bin_label=self.age_bin_labels[age_idx],
                        value=arr[t_index, age_idx],
                    )
                    if yearvec is not None:
                        row["year"] = yearvec[t_index]
                    df_list.append(row)
        df = pd.DataFrame(df_list)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Example plot for histogram results.

        Args:
            key (str): optionally filter which measure to plot
            t_index (int/list): which time index(es) to plot
            fig (Figure): existing figure to draw on
            style (str): style to use
            fig_kw (dict): passed to figure creation
            plot_kw (dict): passed to bar()
        """
        flat = self.results.flatten()
        if "yearvec" in flat:
            yearvec = flat.pop("yearvec").values
        else:
            yearvec = np.arange(self.ntpts, dtype=float)

        # Possibly filter results by key
        if key is not None:
            flat = {k: v for k, v in flat.items() if key.lower() in k.lower()}

        if not flat:
            print("No matching results to plot.")
            return None

        # Figure setup
        if fig_kw is None:
            fig_kw = {}
        if plot_kw is None:
            plot_kw = {}
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes

            if not sc.isiterable(axs):
                axs = [axs]

            # Default choice of time
            if t_index is None:
                # Just pick a few
                t_index = np.linspace(0, self.ntpts - 1, min(self.ntpts, 5), dtype=int)

            for ax, (labelkey, arr) in zip(axs, flat.items()):
                # Plot each selected time index
                for tid in t_index:
                    hist_vals = arr[tid, :]
                    label = f"t={yearvec[tid]:.2f}"
                    ax.bar(np.arange(len(self.age_bin_centers)),
                           hist_vals, alpha=0.5, label=label, **plot_kw)
                ax.set_xticks(np.arange(len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_ylabel("Count")
                ax.set_title(labelkey)
                ax.legend()
            sc.figlayout(fig)
        return fig


# --- Another example monitor: states_consistency_monitor ---
class states_consistency_monitor(Monitor):
    """
    Simple analyzer to track/verify that certain states in "typhoid" remain
    consistent. For demonstration only. Raises an error if states overlap
    incorrectly or fail to cover all agents.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        # Called by the loop, but you could do logic here
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        Expects sim.diseases.typhoid to have states: unexposed, susceptible,
        prepatent, acute, subclinical, chronic, recovered, etc.
        """
        # This assumes your sim has a disease named 'typhoid'
        if "typhoid" not in sim.diseases:
            return  # no checks needed if that disease doesn't exist

        typ = sim.diseases.typhoid

        # Example sets of flags we expect
        # Mutually exclusive checks
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent &
                      typ.acute & typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        # Collectively exhaustive: any agent must be in at least one
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        # If any is false => fail
        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])

        if not checkall.all():
            self.success = False
            msg = "States consistency monitor found a mismatch:\n"
            if not mut_exc_1:
                msg += " - Some agent is in multiple states (unexposed, susceptible, etc.).\n"
            if not mut_exc_2:
                msg += " - Overlap in asymptomatic & symptomatic.\n"
            if not mut_exc_3:
                msg += " - Overlap in susceptible & infected.\n"
            if not mut_exc_4:
                msg += " - Overlap in unexposed & infected.\n"
            if not coll_exh:
                msg += " - Not all agents fall into known states.\n"
            raise ValueError(msg)

        return
--------------------------------------------------------------------------------

Usage Notes:
• The histograms_by_age_sex_monitor can be used in your sim by adding it to sim.pars.analyzers or sim.analyzers.  
• The states_consistency_monitor is purely illustrative—modify or remove checks as needed for your specific disease states.  
• Certain references assume a disease named 'typhoid' is defined in sim.diseases. Adjust if your disease has a different name or states.