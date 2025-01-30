"""
Define "passive" (non-interfering) observation methods for a Starsim simulation.

These classes derive from starsim.Analyzer because they need to be executed at
specific points in the simulation workflow. Conceptually, these analyzers collect
or compute metrics on the results during or after the sim run, but do not alter
the course of the simulation.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt

__all__ = [
    "Monitor",
    "histograms_by_age_sex_monitor",
    "states_consistency_monitor"
]

# A convenience message for unimplemented methods
SORRY_MSG = "This method is not implemented yet."

# ---------------------------------------------------------------------
# Utility functions: inlined from "typhoidsim" equivalents
# ---------------------------------------------------------------------

def generate_age_bin_labels(age_bins):
    """
    Given an array of age-bin edges, create default labels like
    "0-5", "5-15", "15-50", etc. for each bin.
    """
    labels = []
    for i in range(len(age_bins) - 1):
        labels.append(f"{age_bins[i]}-{age_bins[i+1]}")
    return labels

def get_attr_vals(sim, path, attr):
    """
    Retrieve an attribute from the sim object by traversing a path of keys.

    path: A tuple listing which nested objects to traverse, e.g. ('diseases','typhoid')
    attr: The name of the final attribute, e.g. 'ti_infected'

    Example:
        Suppose path=('diseases','typhoid') and attr='ti_infected':
        1) container = sim.diseases (which is typically a dict)
        2) container = container['typhoid']
        3) values = getattr(container, 'ti_infected')

    Returns the values of that attribute (e.g., an Arr or similar).
    """
    container = sim
    for p in path:
        if isinstance(container, dict):
            container = container[p]  # dictionary-style access
        else:
            container = getattr(container, p)
    values = getattr(container, attr)
    return values


# ---------------------------------------------------------------------
# Base class for analyzers that passively record or measure data
# ---------------------------------------------------------------------
class Monitor(ss.Analyzer):
    """
    Base class for monitors (data collection analyzers). Typically does not
    modify the simulation, only observes it.

    Args:
        period: an optional measurement period (not used directly here, but
                can be used or overridden by child classes).
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the simulation begins running.
        """
        super().init_pre(sim)
        return

    def step(self, sim):
        """
        Called on each simulation step or after each step, depending on the workflow.
        This base class does nothing by default.
        """
        return

    def finalize(self):
        """
        Final cleanup after the simulation has ended.
        """
        super().finalize()
        return

    def plot(self):
        """
        Placeholder method for implementing custom plots of monitor results.
        """
        raise NotImplementedError(SORRY_MSG)

    def to_df(self):
        """
        Convert recorded data into a dataframe, if relevant.
        """
        raise NotImplementedError(SORRY_MSG)


# ---------------------------------------------------------------------
# Monitor: histograms by age and sex
# ---------------------------------------------------------------------
class histograms_by_age_sex_monitor(Monitor):
    """
    Records age/sex histograms of various states each timestep (or aggregated).

    By default, each time step that meets the "record_from <= year <= record_until"
    condition is sampled. If aggregate_time is specified (e.g. "mean", "sum"),
    multiple steps are aggregated into single points. If "subsample", then only
    each resampling_period is recorded. The user can also specify a scaling factor
    to account for partial observation in real data.

    Args:
        age_bins (array): edges of the age bins (e.g. [0,5,15,50,120])
        age_bin_labels (list): optional labels for each bin. If None, generated automatically
        to_record (dict): which attributes to measure. Keys are strings e.g. "infected", values
                          are dict specifying the path, e.g. {"path": ("diseases","typhoid")}
        record_from (float): the start year for observation
        record_until (float): the end year for observation
        aggregate_sex (bool): whether to sum male/female (True) or keep them separate (False)
        aggregate_time (str): "mean", "min", "max", "median", "sum", or "subsample", specifying how
                              multiple time points are aggregated
        scaling (float): scale factor for each count (e.g. 0.9 if only 90% is observed)
        resampling_period (float): if aggregating or subsampling, the interval (in sim time units)
        name (str): optional name for the analyzer
    """

    def __init__(self, *,
                 age_bins       = None,
                 age_bin_labels = None,
                 to_record      = None,
                 record_from    = None,
                 record_until   = None,
                 aggregate_sex  = False,
                 aggregate_time = None,
                 scaling        = 1.0,
                 resampling_period = None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Core bins and label info
        self.age_bins        = sc.promotetoarray(age_bins)
        self.age_bin_labels  = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        # What to record and how
        self.to_record       = to_record
        self.record_from     = record_from
        self.record_until    = record_until
        self.scaling         = scaling
        self.aggregate_sex   = aggregate_sex
        self.aggregate_time  = aggregate_time
        self.resampling_period = resampling_period

        # For time indexing
        self.monitor_step     = None
        self.monitor_period   = None
        self.ntpts            = None
        self.nags             = None
        self.yearvec          = None

        # Storage objects
        self.record   = None  # pointer to function for storing counts
        self.agg_func = None  # np.mean, np.sum, etc., or None
        self.sample   = None  # pointer to function for sampling
        self._apply   = None  # pointer to function that does sex aggregation

        # Internal
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)  # temporary, finer-resolution storage
        self.ti     = 0   # index into the "stocks" arrays during run
        return

    def init_pre(self, sim):
        """Initialize with sim information. Called before run begins."""
        super().init_pre(sim)

        # Step 1: fix start/end times
        self.set_observation_interval(sim)

        # Step 2: get aggregator function (if any)
        aggregation_functions = {
            "mean":    np.mean,
            "min":     np.min,
            "max":     np.max,
            "median":  np.median,
            "sum":     np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.agg_func = aggregation_functions[self.aggregate_time]
        else:
            self.agg_func = None

        # Step 3: figure out sampling
        if self.agg_func is not None and self.aggregate_time != "subsample":
            # E.g. "mean", "sum" => we gather a fine stock, then aggregate at finalize
            self.monitor_step   = round(self.resampling_period / sim.pars.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
            self.sample         = self._aggregate_sampling
        elif self.aggregate_time == "subsample":
            # E.g. record only once every resampling_period
            self.monitor_step   = round(self.resampling_period / sim.pars.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
            self.sample         = self._default_sampling
        else:
            # E.g. no aggregator => record each time step
            self.monitor_step   = 1
            self.monitor_period = sim.pars.dt
            self.sample         = self._default_sampling

        # Step 4: create the time vector that will exist in final results
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)
        self.ntpts   = len(self.yearvec)

        # Step 5: define length of the tracking arrays
        if self.agg_func is None or self.aggregate_time == "subsample":
            self.stock_ntpts = self.ntpts  # we store exactly as many steps as final
        else:
            # we store more fine-grained data (every dt) for the entire period
            stock_year_count = sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt)
            self.stock_ntpts = len(stock_year_count)

        # Step 6: define age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = 0.5 * (self.age_bins[:-1] + self.age_bins[1:])

        # Step 7: define what to record
        if self.to_record is None:
            # Example default: track the presence or time index of certain states in disease "typhoid"
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent","prepatent",
                "ti_acute",    "acute",
                "ti_subclinical","subclinical",
                "ti_chronic",  "chronic",
                "ti_recovered","recovered",
            ]
            self.to_record = {st: dict(path=("diseases","typhoid")) for st in states_of_interest}
            # Also track 'alive'
            self.to_record["alive"] = dict(path=("people",))

        # Step 8: set up result containers
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record '{attrname}' because 'path' is missing in to_record config.")

            # Convert or store info:
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")  # e.g. ti_infected => new_infected
            else:
                attrlbl = f"n_{attrname}"
            label = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # If separate sexes: define "f_..." and "m_..." results
            # If aggregate sexes: define "b_..." results
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f","m"]

            # Create stock results (finer resolution) and final results
            for sx in sexes:
                # Stock result
                self.stocks += [
                    ss.Result(
                        name=f"{sx}_{attrlbl}",
                        module=self.name,
                        shape=(self.stock_ntpts, self.nags),
                        scale=False,  # not scaled by pop factor here
                        label=f"{sx}_{label}"
                    )
                ]
                # Final result
                self.results += [
                    ss.Result(
                        name=f"{sx}_{attrlbl}",
                        module=self.name,
                        shape=(self.ntpts, self.nags),
                        scale=True,  # final results scaled
                        label=f"{sx}_{label}"
                    )
                ]

        # Also store yearvec
        self.results += [
            ss.Result(name="yearvec", module=self.name,
                      shape=(self.ntpts,), dtype=float, scale=False,
                      label="Calendar years (float)")
        ]

        # Step 9: pick record function
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Decide how to record data based on aggregated vs non-aggregated sexes. """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """Ensure record_from/record_until are consistent with sim start/end times."""
        start_year = sim.pars.start if self.record_from is None else self.record_from
        stop_year  = sim.pars.stop  if self.record_until is None else self.record_until
        # Clamp them to [sim.pars.start, sim.pars.stop]
        start_year = max(start_year, sim.pars.start)
        stop_year  = min(stop_year, sim.pars.stop)
        self.record_from = start_year
        self.record_until= stop_year
        return

    # ---------------------------------------------------------------------
    # Recording functions (allow a single function call to handle f/m or combined)
    # ---------------------------------------------------------------------
    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        For separate sexes, store female and male counts in separate arrays.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        For aggregated sexes, store them in a single array keyed with "b_".
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    # ---------------------------------------------------------------------
    # Actual sampling on each step
    # ---------------------------------------------------------------------
    def step(self, sim):
        """
        Called each step after the sim updates. If within the observation window,
        record or accumulate data. The "sample" method decides how often to record
        (e.g., every dt or aggregated).
        """
        current_year = sim.t.now('year')
        if current_year >= self.record_from and current_year <= self.record_until:
            self.sample(sim)
        return

    def _default_sampling(self, sim):
        """
        Record data only when the sim.ti matches the "monitor_step" – if step=1, record every step.
        """
        if (sim.t.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Always store data in stocks; actual final aggregation is done in finalize().
        """
        self._apply(sim)
        self.ti += 1
        return

    def _apply_individual_sexes(self, sim):
        """
        For each attribute, count how many living female vs male agents
        satisfy that state, within each age bin.
        """
        ti = sim.t.ti
        people = sim.people
        living_males  = people.male & people.alive
        living_female = people.female & people.alive

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = get_attr_vals(sim, path, attrname)

            if attrname.startswith("ti_"):  # newly triggered on this timestep
                f_uids = ((vals==ti) & living_female).uids
                m_uids = ((vals==ti) & living_males).uids
            else:  # boolean states
                f_uids = (vals & living_female).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(people.age[f_uids],
                                                 bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(people.age[m_uids],
                                                 bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        For each attribute, combine male/female counts into one array.
        """
        ti = sim.t.ti
        people = sim.people
        living = people.alive

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = get_attr_vals(sim, path, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals==ti) & living).uids
            else:
                b_uids = (vals & living).uids

            b_vals = self.scaling * np.histogram(people.age[b_uids],
                                                 bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    # ---------------------------------------------------------------------
    # Finalization
    # ---------------------------------------------------------------------
    def finalize(self):
        """
        Called once at the end of the simulation. Optionally perform
        time aggregation on the stored data, then store into self.results.
        """
        # For each stock array, if we have aggregator, apply it
        for stock_name, stock_arr in self.stocks.items():
            if stock_name == "timevec":
                continue
            if isinstance(stock_arr, ss.Result):
                arr = stock_arr.values
                final = self.aggregate(arr) if self.agg_func else arr
                # find corresponding final results array
                self.results[stock_name][:] = final

        # Fill yearvec
        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return

    def aggregate(self, arr):
        """
        Aggregate the stored data using e.g. sum or mean, based on self.agg_func.
        If remainder steps do not divide evenly, we handle them in a final partial bin.
        """
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            return arr

        # number of recorded steps in stock vs grouping factor
        remainder = self.stock_ntpts % self.monitor_step
        n_groups = (self.stock_ntpts - remainder)
        # reshape except leftover
        main_part = arr[:n_groups]  # shape => (n_groups, n_bins)
        main_3D = main_part.reshape(-1, self.monitor_step, arr.shape[1])  # => (n_outer, step, nags)
        down_main = self.agg_func(main_3D, axis=1)

        # handle remainder
        if remainder:
            leftover = arr[-remainder:]  # shape => (remainder, nags)
            down_left = self.agg_func(leftover, axis=0)  # => (nags,)
            out = np.vstack([down_main, down_left[None,:]])
        else:
            out = down_main
        return out

    # ---------------------------------------------------------------------
    # Plotting and export
    # ---------------------------------------------------------------------
    def to_df(self):
        """
        Convert final results into a DataFrame: one row per (year, age bin, result).
        """
        dfs = []
        for reskey, resvalue in self.results.items():
            if reskey == "yearvec":
                continue
            if not isinstance(resvalue, ss.Result):
                continue
            for ab_idx in range(resvalue.shape[1]):
                data = {
                    "label":    reskey,
                    "x":        resvalue[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year":     self.results["yearvec"][:]
                }
                dfs.append(pd.DataFrame(data))
        if dfs:
            return pd.concat(dfs, axis=0).reset_index(drop=True)
        else:
            return pd.DataFrame()

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Simple bar plots for selected time indices of the final histogram data.
        """
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        # figure out which keys to keep
        if key is not None:
            flat = {k:v for k,v in flat.items() if k.startswith(key)}

        # setup figure
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor  = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        fig_kw = sc.mergedicts({'figsize': default_figsize*figsize_factor}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)

        if fig is None:
            fig, axs = sc.getrowscols(n=len(flat), make=True, **fig_kw)
        else:
            axs = fig.axes
        if not sc.isiterable(axs):
            axs = [axs]

        # time vector
        yearvec = self.results['yearvec'][:]
        if t_index is None and len(yearvec)>2:
            t_index = np.random.choice(len(yearvec)-1, size=min(5, len(yearvec)-1), replace=False)
        elif t_index is None:
            t_index = [0]

        # do actual plotting
        for ax, (resname, resobj) in zip(axs, flat.items()):
            for tidx in sorted(t_index):
                ax.bar(np.arange(self.nags),
                       resobj[tidx,:],
                       alpha=0.2,
                       label=f"t={yearvec[tidx]:.2f}",
                       **plot_kw)
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels)
            ax.set_title(resobj.label if resobj.label else resname)
            ax.set_xlabel("Age (years)")
            ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy',
                       fig_kw=None, plot_kw=None):
        """
        Plot a waterfall-like representation of how the distribution evolves over time.

        The approach is to plot each selected time step's binned distribution offset
        by a small vertical shift, so you can see how it changes over time.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop('yearvec', None)

        if key is not None:
            flat = {k:v for k,v in flat.items() if k.startswith(key)}

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        fig_kw = sc.mergedicts({'figsize': default_figsize*figsize_factor}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        y_scaling = plot_kw['y_scaling']  # vertical offset
        yearvec = self.results['yearvec'][:]
        npts = len(yearvec)
        if npts < max_timepoints:
            T = npts
        else:
            T = max_timepoints
        t_indices = np.linspace(0, npts-1, T, dtype=int)

        # figure
        if fig is None:
            fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
        else:
            axs = fig.axes
        if not sc.isiterable(axs):
            axs = [axs]

        for ax, (resname, resobj) in zip(axs, flat.items()):
            for idx, ti in enumerate(t_indices):
                data_ti = resobj[ti,:].copy()
                total = data_ti.sum()
                if total <= 0:
                    # skip this if no data
                    continue
                # approximate distribution via random draws
                try:
                    # Weighted random draw from self.age_bin_centers
                    pvals = data_ti / total
                    count = self.nags*100
                    samples = np.random.choice(self.age_bin_centers, p=pvals, size=count)
                    kde = gaussian_kde(samples)
                    xgrid = self.age_bin_centers
                    kde_curve = kde(xgrid)
                    # scale for plotting
                    kde_curve = kde_curve / kde_curve.max()
                    offset_curve = kde_curve + y_scaling*idx
                    # bar chart also
                    barvals = data_ti / data_ti.max()
                    barvals += y_scaling*idx
                    # plot
                    ax.fill_between(xgrid, y_scaling*idx, offset_curve,
                                    color='#2f72de', alpha=0.3)
                    ax.bar(xgrid, barvals - y_scaling*idx,
                           bottom=y_scaling*idx, color='#2f72de', alpha=0.3, edgecolor='white')
                    ax.plot(xgrid, offset_curve, color='black', alpha=0.7)
                except:
                    pass

            ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
            ax.set_xlabel("Age (years)")
            # set y labels
            all_yticks = [y_scaling*i for i in range(len(t_indices))]
            ax.set_yticks(all_yticks)
            labels = [f"{yearvec[i]:.2f}" for i in t_indices]
            ax.set_yticklabels(labels)
            ax.set_ylabel("Year")
            ax.set_title(resobj.label if resobj.label else resname)
        sc.figlayout(fig=fig)
        return fig


# ---------------------------------------------------------------------
# Monitor: consistency check
# ---------------------------------------------------------------------
class states_consistency_monitor(Monitor):
    """
    Example monitor that checks for logic mistakes in certain disease states.
    This is just an illustration of a custom "debug" or "validation" step.
    If a mismatch is detected, this analyzer raises an exception.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name    = "states_consistency"
        self.success = True
        return

    def step(self, sim):
        """
        Optionally check states after each step. This version only checks
        if there is a disease named "typhoid" and validates certain booleans.
        """
        # If "typhoid" doesn't exist, skip
        if 'typhoid' not in sim.diseases:
            return

        typhoid = sim.diseases['typhoid']

        # Put in placeholder checks for mutually exclusive states, etc.
        # We'll assume these arrays exist.
        # Are these states truly exclusive? For example:
        #   unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered
        # check that no agent is in multiple simultaneously:
        stnames = ['unexposed','susceptible','prepatent','acute','subclinical','chronic','recovered']
        # unify them into one big boolean array of shape (n_agents, len(stnames))
        # We'll do a quick check with or logic
        exclusive_arrays = [getattr(typhoid, st) for st in stnames]
        # sum across columns
        sum_of_sts = np.zeros(len(sim.people), dtype=int)
        for arr in exclusive_arrays:
            # arr is a BoolArr
            sum_of_sts += arr.values.astype(int)

        # If any agent is in more than one => sum_of_sts>1
        if (sum_of_sts > 1).any():
            raise ValueError("Agent found in multiple states that should be mutually exclusive.")

        # collectivity: (unexposed | susceptible | prepatent | acute | subclinical | chronic | recovered | dead) should be all True
        coll_all = typhoid.unexposed | typhoid.susceptible | typhoid.prepatent | \
                   typhoid.acute | typhoid.subclinical | typhoid.chronic | typhoid.recovered | sim.people.dead
        if not coll_all.all():
            raise ValueError("States are not collectively exhaustive for at least one agent.")

        return

    def finalize(self):
        """
        Called at the end of the simulation. Nothing special here, but
        can confirm success or do other final checks.
        """
        if not self.success:
            print("[WARNING] Some states didn't pass consistency checks.")
        super().finalize()
        return