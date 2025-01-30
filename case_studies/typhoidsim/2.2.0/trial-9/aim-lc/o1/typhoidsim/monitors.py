"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

Derived from starsim's Analyzers because they need to be executed in a specific
part of the simulation workflow.

This module emphasizes a functional distinction between classes that only
subsample and/or aggregate simulated data (monitors), and classes that can optionally
take empirical data as input and perform additional calculations (e.g., for
optimization or calibration).
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


# --------------------------------------------------------------------------
# Helper functions replacing references to typhoidsim
# --------------------------------------------------------------------------

_sorry_mssg = (
    "This method is not implemented in the base Monitor class. You can override it if needed."
)

def generate_age_bin_labels(bins):
    """
    Construct string labels for each consecutive pair of bin edges,
    e.g. [0, 5, 10] -> ['0-5', '5-10'].
    """
    labels = []
    for i in range(len(bins) - 1):
        labels.append(f"{bins[i]}-{bins[i+1]}")
    return labels

def get_attr_vals(sim, path, attrname):
    """
    Retrieve an attribute from the sim object, following a "path" of nested objects.
    For instance, path=("diseases","typhoid") means sim.diseases["typhoid"], and
    attrname="acute" means sim.diseases["typhoid"].acute.
    """
    obj = sim
    for part in path:
        # Attempt dictionary-style or attribute-style access
        if isinstance(obj, (dict, ss.ndict)) and part in obj:
            obj = obj[part]
        else:
            # Fallback to standard attribute
            obj = getattr(obj, part)
    if not hasattr(obj, attrname):
        raise AttributeError(f"Path {path} found, but '{attrname}' not found on that object.")
    return getattr(obj, attrname)


# --------------------------------------------------------------------------
# Base monitor
# --------------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes that do not
    alter the course of simulation.

    Args:
        period (float): if relevant, a time period for how often the monitor runs.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """ Called before the simulation begins. """
        super().init_pre(sim)
        return

    def plot(self):
        """ Not implemented in the base Monitor class. """
        raise NotImplementedError(_sorry_mssg)

    def to_df(self):
        """ Not implemented in the base Monitor class. """
        raise NotImplementedError(_sorry_mssg)


# --------------------------------------------------------------------------
# Histogram-by-age monitor
# --------------------------------------------------------------------------

class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, scaling=1.0, as if we had perfect observation of the population.

    Args:
        age_bins (list/array): edges of the age bins to use.
        age_bin_labels (list/None): custom labels for each bin; if None, auto-generate.
        to_record (dict): mapping from state attr -> dictionary of "path", plus optional
                          "dtype" and "label".
        record_from (float): start time for the monitor (in sim year units).
        record_until (float): end time for the monitor (in sim year units).
        aggregate_sex (bool): whether to aggregate sexes into a single bin ("b_") or keep female (f_) and male (m_).
        aggregate_time (str/None): how to aggregate over time (e.g. "mean","sum").
        scaling (float): multiply recorded values by this factor.
        resampling_period (float/None): how often to record if using an aggregation function.
        name (str/None): name for this monitor (for results).
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False,
                 aggregate_time=None, scaling=1.0, resampling_period=None,
                 name=None):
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
        self.ti = 0

        # Internal attributes set later
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags  = None
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None

        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)  # "stock" results
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        # Decide on how to handle time aggregation
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period/sim.pars.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Create year vector
        self.set_observation_interval(sim)
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            # record each step
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            # store everything, aggregate at end
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # number of steps in the "stock" array is each sim dt from start->end
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = 0.5*(self.age_bins[0:-1] + self.age_bins[1:])

        # By default, e.g. track some disease states + "alive"
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            # path here is typically ("diseases", "typhoid"), or ("people", )
            default_dict = {st: dict(path=("diseases", "typhoid")) for st in states_of_interest}
            default_dict["alive"] = dict(path=("people",))
            self.to_record = default_dict

        # Create and store "stock" results in self.stocks, plus final self.results
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record '{attrname}' because 'path' is missing from its configuration."
                )
            # Label logic
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # Keep sexes separate or aggregated
            if self.aggregate_sex:
                sexes = ["b"]  # single bin
            else:
                sexes = ["f", "m"]

            for sx in sexes:
                self.stocks += [
                    ss.Result(self.name, f"{sx}_{attrlbl}",
                              shape=(self.stock_ntpts, self.nags),
                              dtype=float, scale=False, label=f"{sx}_{reslbl}")
                ]
                self.results += [
                    ss.Result(self.name, f"{sx}_{attrlbl}",
                              shape=(self.ntpts, self.nags),
                              dtype=float, scale=True, label=f"{sx}_{reslbl}")
                ]

        # Also store a "yearvec"
        self.results += [ss.Result(self.name, f"yearvec",
                                   shape=(self.ntpts,),
                                   dtype=float, scale=False,
                                   label="Calendar years")
                         ]

        # Finished
        self.configure_recording_functions()
        return

    def set_observation_interval(self, sim):
        """
        Fix the observation bounds if not set. Ensures we do not exceed sim's start/end.
        """
        start_year = self.record_from
        stop_year = self.record_until
        if start_year is None and stop_year is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif start_year is not None and stop_year is None:
            start_year = max(start_year, sim.pars.start)
            stop_year = sim.pars.stop
        elif start_year is None and stop_year is not None:
            start_year = sim.pars.start
            stop_year = min(stop_year, sim.pars.stop)
        self.record_from = start_year
        self.record_until = stop_year
        return

    def configure_recording_functions(self):
        """
        Decide how we record (either separate sexes or aggregated).
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    # Two helper for storing data into the results
    def _record_fm(self, f_vals, m_vals, stock_name):
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    # Two apply() variants for sexes
    def _apply_individual_sexes(self, sim):
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)
            # Distinguish "ti_" states (which record time index) from boolean states
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_femal).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_femal).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        ti = sim.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    # Two sampling methods (direct or aggregator)
    def _default_sampling(self, sim):
        """
        Called each step if no time aggregation is used.
        """
        if (sim.ti % self.monitor_step) == 0:  # Actually check integer rounding
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Called each step, but data is aggregated at finalize time.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        If using a time aggregator, group dt-size slices into the aggregator function.
        """
        if not self.agg_func:
            return vals
        remainder = self.stock_ntpts % self.monitor_step
        main_length = self.stock_ntpts - remainder
        # shape is e.g. (time, n_agebins)
        reshaped_data = vals[:main_length].reshape(-1, int(self.monitor_step), self.nags)
        downsampled_main = self.agg_func(reshaped_data, axis=1)
        if remainder == 0:
            return downsampled_main
        # remainder
        tail = vals[-remainder:]
        downsampled_tail = self.agg_func(tail, axis=0)[None, :]
        return np.vstack([downsampled_main, downsampled_tail])

    def apply(self, sim):
        """
        Called at sim.step(). If within the time window, do our sampling.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Once the sim is complete, aggregate if needed and move from stocks -> final results.
        """
        for stock_name in self.stocks:
            if self.agg_func:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec

        super().finalize_results()
        return

    def to_df(self):
        """
        Convert the final results to a dataframe.

        Columns: label, x, age_bin_lb, age_bin_ub, age_bin_label, year
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue  # We'll handle it as 'year' in each row
            # shape = (ntpts, nags)
            for ab_idx in range(res_value.shape[1]):
                subdata = {
                    "label": res_name,
                    "x":     res_value[:, ab_idx],
                    "age_bin_lb":  self.age_bins[ab_idx],
                    "age_bin_ub":  self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(subdata))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Simple bar-plot illustration at a few time indices.

        Args:
            key (str): If provided, only plot results whose name matches this substring.
            t_index (List[int]): Indices into yearvec to plot. If None, pick 5 randomly.
            fig (Figure): if not None, place subplots in an existing figure.
            style (str): plotting style (e.g. "fancy", "simple", or None).
            fig_kw, plot_kw: passed to matplotlib figure or plot calls.
        """
        flat = self.results.flatten()
        if "yearvec" in flat:
            yearvec = flat.pop('yearvec')
        else:
            yearvec = np.arange(self.ntpts)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        figsize = default_figsize*figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'alpha': 0.2}, plot_kw)

        # Choose time indices
        if t_index is None:
            if len(yearvec) > 2:
                picks = min(5, len(yearvec)-1)
            else:
                picks = len(yearvec)
            t_index = np.random.choice(len(yearvec), picks, replace=False)

        # Filter if user provided a "key"
        if key:
            flat = {k: v for k, v in flat.items() if key in k.lower()}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, res_array) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    # shape is (ntpts, nags)
                    # bar-plot of res_array[tidx, :] vs age_bin_centers
                    bar_data = res_array[tidx, :]
                    ax.bar(np.arange(self.nags),
                           height=bar_data,
                           label=f"t={yearvec[tidx]:.1f}",
                           **plot_kw)
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(res_name)
                ax.set_xlabel("Age bins")
                ax.legend()
            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16,
                       fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Example alternative visualization that attempts a 2D 'waterfall' or 'stacked' plot
        across time for each age bin. (Experimental, can be adapted to more advanced usage.)
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        if "yearvec" in flat:
            yearvec = flat.pop('yearvec')
        else:
            yearvec = np.arange(self.ntpts)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        figsize = default_figsize*figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        # Limit how many tpoints to show
        ntpts = self.ntpts if self.ntpts <= max_timepoints else max_timepoints
        t_indices = np.linspace(0, self.ntpts-1, ntpts).astype(int)
        y_scaling = plot_kw.pop('y_scaling')

        if key:
            flat = {k: v for k, v in flat.items() if key in k.lower()}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                for idx_i, ti in enumerate(t_indices):
                    data_ti = arr[ti, :]
                    if data_ti.sum() > 0:
                        # Attempt to produce a "kde" by sampling from the age_bin_centers with weights = data_ti
                        samples = np.repeat(self.age_bin_centers, np.round(data_ti).astype(int))
                        if len(samples) >= 2:
                            kde = gaussian_kde(samples)
                            k = kde(self.age_bin_centers)
                            k = k/k.max() + y_scaling*idx_i
                            ax.fill_between(self.age_bin_centers, y_scaling*idx_i, k,
                                            color='#2f72de', alpha=0.3)
                            ax.plot(self.age_bin_centers, k, color='black', alpha=0.7)
                        # Also show a bar
                        normalized = data_ti/data_ti.max() if data_ti.max() else data_ti
                        ax.bar(self.age_bin_centers, normalized,
                               bottom=y_scaling*idx_i, color='#2f72de',
                               alpha=0.4, edgecolor='white')
                    # else no data

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[t]:.2f}" for t in t_indices])
                ax.set_ylabel("Year (approx)")
                ax.set_title(res_name)
            sc.figlayout(fig=fig)
        return fig


# --------------------------------------------------------------------------
# Consistency check monitor
# --------------------------------------------------------------------------

class states_consistency_monitor(Monitor):
    """
    Simple debug monitor that checks that certain disease states in the sim are
    mutually exclusive and collectively exhaustive. Adjust for your states as needed.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        """
        Called after each timestep to do the checks.
        """
        return self.apply(sim)

    def apply(self, sim):
        """
        Example checks on disease states that should be mutually exclusive
        or collectively exhaustive. Adapt as needed.
        """
        # Example: "typhoid" disease states. Adjust for your own states.
        if "typhoid" not in sim.diseases:
            return  # no checks needed

        typ = sim.diseases["typhoid"]

        # Example sets of states.
        # Possibly not relevant if you have different states in your code.
        # Everything below is just an example:

        # 1) Mutually exclusive example
        #    (unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered)
        s1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
               typ.subclinical & typ.chronic & typ.recovered).any()
        # 2) Another example: symptomatic vs. asymptomatic
        s2 = ~(typ.asymptomatic & typ.symptomatic).any()
        # 3) Another example
        s3 = ~(typ.susceptible & typ.infected).any()
        # 4) Another example
        s4 = ~(typ.unexposed & typ.infected).any()

        if not s1:
            raise ValueError("Error: states that should be mutually exclusive are overlapping (1).")
        if not s2:
            raise ValueError("Error: states that should be mutually exclusive are overlapping (2).")
        if not s3:
            raise ValueError("Error: states 'susceptible' and 'infected' overlap (3).")
        if not s4:
            raise ValueError("Error: states 'unexposed' and 'infected' overlap (4).")

        # 5) Collectively exhaustive example: all states + "dead" covers all agents
        s5 = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
              typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()
        if not s5:
            raise ValueError("Error: states are not collectively exhaustive.")

        # Combine:
        checkall = np.array([s1, s2, s3, s4, s5])
        if not checkall.all():
            self.success = False
        return

    def plot(self):
        """ Not applicable for a simple consistency check. """
        raise NotImplementedError(_sorry_mssg)

    def to_df(self):
        """ Not applicable for a simple consistency check. """
        raise NotImplementedError(_sorry_mssg)