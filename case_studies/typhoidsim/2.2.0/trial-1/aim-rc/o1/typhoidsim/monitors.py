Below is a refactored version of the code, removing references to any external “typhoidsim” package and adding simple helper functions where needed. The structure, functionality, and style remain the same as the original code, but are now directly compatible with the Starsim library.

--------------------------------------------------------------------------------
"""
Define "passive" observation methods -- i.e., analyzers in Starsim that do not
alter disease progression but collect and/or aggregate data from the simulation.

The base classes here inherit from ss.Analyzer and are conceptually "monitors."
They do not contribute to changes in the simulation; rather, they capture or
summarize key information over time.

Note: any references to “typhoidsim” defaults or utilities have been removed. 
Helper functions are defined locally below instead.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


__all__ = ["Monitor",
           "histograms_by_age_sex_monitor",
           "states_consistency_monitor"]


# ------------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------------

def generate_age_bin_labels(age_bins):
    """
    Generate labels (e.g., "0-5", "5-10") from the passed age bins.
    """
    labels = []
    for i in range(len(age_bins) - 1):
        labels.append(f"{age_bins[i]}-{age_bins[i+1]}")
    return labels


def get_attr_vals(sim, path, attrname):
    """
    Retrieve an attribute from the sim object using a path tuple.

    For example, if path = ('diseases', 'typhoid'), we do:
      obj = sim.diseases.typhoid
    then get obj.attrname.

    If path = ('people',), we do:
      obj = sim.people
    then get obj.attrname.
    """
    obj = sim
    for p in path:
        obj = getattr(obj, p)
    val = getattr(obj, attrname)
    return val


# A placeholder for a "not implemented" message
sorry_msg = "Monitor does not implement this method yet."


# ------------------------------------------------------------------------
# Base monitor class
# ------------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for "passive" analyzers (monitors).

    By default, these monitors record data at each timestep, but do not
    alter the simulation.
    """

    def __init__(self, period=None, **kwargs):
        """
        Args:
            period (float): The (optional) period of data collection, in sim time units.
        """
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        """
        By default, monitors do not implement a built-in plot method.
        """
        raise NotImplementedError(sorry_msg)

    def to_df(self):
        """
        By default, monitors do not implement a built-in to_df method.
        """
        raise NotImplementedError(sorry_msg)


# ------------------------------------------------------------------------
# histograms_by_age_sex_monitor
# ------------------------------------------------------------------------

class histograms_by_age_sex_monitor(Monitor):
    """
    Records counts by age and sex (or aggregated) at each timestep within a user-
    specified date range, and provides methods for optional time-aggregation
    (e.g., sum, mean, etc.). Scales (multiplies) the output if desired, e.g., to
    reflect imperfect real-world sampling.

    Example usage:
        mon = histograms_by_age_sex_monitor(
            age_bins=[0, 5, 15, 50, 100],
            record_from=2020,
            record_until=2025,
            aggregate_sex=False,
            aggregate_time='mean',
            scaling=0.9
        )
        sim = ss.Sim(diseases='typhoid', analyzers=[mon])
        sim.run()
        fig = mon.plot()
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Age bin parameters
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.array([0, 5, 10, 15, 20])
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        # Recording parameters
        self.to_record    = to_record
        self.record_from  = record_from
        self.record_until = record_until
        self.scaling      = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Internal counters
        self.ti = 0
        self.monitor_step   = None  # number of "dt" in one resampling period
        self.monitor_period = None
        self.ntpts          = None  # Number of final timepoints
        self.nags           = None  # Number of age groups
        self.yearvec        = None  # Discrete times used by the monitor
        self.record         = None  # Reference to the function used for recording
        self.agg_func       = None
        self.sample         = None
        self._apply         = None
        self.stock_ntpts    = None

        # Storage
        self.stocks  = ss.Results(self.name)  # "stock" data (before final aggregation)
        return

    def init_pre(self, sim):
        """
        Perform initial configuration:
          - set the date range,
          - set up the final tempo of re-sampling,
          - allocate results arrays,
          - configure aggregator functions
          - define which attributes to record, etc.
        """
        super().init_pre(sim)

        # 1) Decide start/end times
        self.set_observation_interval(sim)

        # 2) Decide aggregator function from user input
        aggregation_functions = {
            "mean":    np.mean,
            "min":     np.min,
            "max":     np.max,
            "median":  np.median,
            "sum":     np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step   = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func       = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step   = 1
            self.monitor_period = sim.dt

        # 3) Build time vector for final results
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # 4) Decide how we sample/collect data
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            # Direct sampling
            self.sample      = self._default_sampling
            self.ntpts       = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            # We'll store data each sim timestep and then apply an aggregator
            self.sample      = self._aggregate_sampling
            self.ntpts       = len(self.yearvec)
            step_dt          = sc.inclusiverange(self.record_from, self.record_until, sim.dt)
            self.stock_ntpts = len(step_dt)

        # 5) Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: i for i, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers    = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # 6) Decide which states or attributes to record
        if self.to_record is None:
            # Provide a default set of boolean states to track
            # (Even though we call this "typhoid" below, it can be used for any disease with those states)
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            # Also store "alive" from People
            self.to_record.update(dict(alive=dict(path=("people",))))

        # 7) Create arrays in self.stocks, plus final results
        #    We create separate arrays for female ("f_"), male ("m_"), or combined ("b_")
        self.attrname_to_stockname = {}

        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname}: 'path' is missing from 'to_record' dictionary entry.")

            # If user did not specify dtype, treat as float
            res_dtype = specs.get("dtype", float)

            # Convert e.g. "ti_infected" to "n_ti_infected" or "new_infected", etc. 
            # Here we keep it simple: "ti_infected" -> "new_infected" etc.
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl  = specs.get("label", attrlbl)

            self.attrname_to_stockname[attrname] = attrlbl

            if self.aggregate_sex:
                sexes = ["b"]  # single aggregated dimension
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                # Stock arrays (kept at each sim step or partial aggregator step)
                self.stocks += [
                    ss.Result(self.name, f"{sex}_{attrlbl}",
                              (self.stock_ntpts, self.nags),
                              dtype=res_dtype, scale=False, label=f"{sex}_{reslbl}")
                ]
                # Final results arrays
                self.results += [
                    ss.Result(self.name, f"{sex}_{attrlbl}",
                              (self.ntpts, self.nags),
                              dtype=res_dtype, scale=True, label=f"{sex}_{reslbl}")
                ]

        # Also store the final "yearvec" for reference
        self.results += [
            ss.Result(self.name, "yearvec", (self.ntpts,), 
                      dtype=float, scale=False, label="Calendar years")
        ]

        # 8) Decide how to record sexes
        self.configure_recording_functions()

        return

    def configure_recording_functions(self):
        """
        Decide whether we record sexes separately or aggregated.
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Determine correct endpoints of the observation period, if not explicitly supplied.
        """
        starty = sim.pars.start
        stopy  = sim.pars.stop

        # user might have partial intervals
        if self.record_from is None and self.record_until is None:
            self.record_from, self.record_until = starty, stopy
        elif self.record_from is not None and self.record_until is None:
            self.record_from = max(self.record_from, starty)
            self.record_until = stopy
        elif self.record_from is None and self.record_until is not None:
            self.record_from = starty
            self.record_until = min(self.record_until, stopy)
        # else if both are set, do nothing
        return

    # ----------------------------------------------------------------
    # Recording sexes
    # ----------------------------------------------------------------

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Store separate female & male arrays at index self.ti in self.stocks.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Store an aggregated array "b_" with no separation by sex.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    # ----------------------------------------------------------------
    # Data sampling each step
    # ----------------------------------------------------------------

    def _apply_individual_sexes(self, sim):
        """
        Record data for each sex separately.
        """
        ti = sim.ti
        living = sim.people.alive
        liv_m = sim.people.male & living
        liv_f = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            # If it's a "ti_xxx" attribute, interpret it as "the sim.ti at which event occurred"
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & liv_f).uids
                m_uids = ((vals == ti) & liv_m).uids
            else:
                # by default interpret as a boolean array
                f_uids = (vals & liv_f).uids
                m_uids = (vals & liv_m).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)

        return

    def _apply_aggregated_sexes(self, sim):
        """
        Record data aggregated across all sexes.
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

    def _default_sampling(self, sim):
        """
        Record once every self.monitor_step, typically 1. 
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Always sample each step, then we aggregate in finalize_results().
        """
        self._apply(sim)
        self.ti += 1
        return

    # ----------------------------------------------------------------
    # Aggregation and final steps
    # ----------------------------------------------------------------

    def aggregate(self, vals):
        """
        If self.agg_func is defined, reshape data to aggregator size,
        apply aggregator, and handle any remainder. Otherwise, pass it through.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped  = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            # e.g., aggregator across the bulk, then aggregator across remainder
            main_out = self.agg_func(reshaped, axis=1)
            if main_out.shape[0] == self.ntpts:
                return main_out
            # handle remainder
            leftover_agg = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([main_out, leftover_agg[None, :]])
        else:
            return self.agg_func(reshaped, axis=1)

    # ----------------------------------------------------------------

    def apply(self, sim):
        """
        Called each step; if time is in the record window, sample it.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Aggregate data (if needed) and store it in self.results arrays.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Convert final results to a pandas DataFrame, with columns:
            [label, x, age_bin_lb, age_bin_ub, age_bin_label, year]
        """
        dfs = []
        # Grab the final sets
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue  # skip scalar yearvec arrays
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label":         res_name,
                    "x":             res_value[:, ab_idx],
                    "age_bin_lb":    self.age_bins[ab_idx],
                    "age_bin_ub":    self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year":          self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Simple method to plot the raw histogram by age for a chosen set of timepoints.

        Args:
            key (str):        partial name of which results to plot
            t_index (list):   which final time indices to plot
            fig (Figure):     optional existing figure
            style (str):      plotting style
            fig_kw (dict):    passed to plt.subplots()
            plot_kw (dict):   passed to ax.bar() or ax.plot()
        """
        import matplotlib.pyplot as plt

        # Flatten results
        flat = self.results.flatten()
        # remove 'yearvec' if present
        if 'yearvec' in flat:
            flat.pop('yearvec')

        # Identify subset if user wants only specific keys
        if key is not None:
            flat = {k:v for k,v in flat.items() if k.startswith(key)}

        # Determine plot arrangement
        n_plots  = len(flat)
        n_cols   = int(np.ceil(np.sqrt(n_plots)))
        n_rows   = int(np.ceil(n_plots / n_cols))

        # Default figure size for many subplots
        default_figsize = np.array([8,6])
        figsize_factor  = max(1, min(1.5, (n_cols - 3)/6 + 1))
        figsize         = tuple(default_figsize * figsize_factor)

        fig_kw  = sc.mergedicts(dict(figsize=figsize), fig_kw)
        plot_kw = sc.mergedicts(dict(alpha=0.5), plot_kw)

        # Timepoints
        yearvec = self.results['yearvec'] if 'yearvec' in self.results else None
        if yearvec is None:
            # if yearvec is not stored, just build a numeric vector
            yearvec = np.arange(self.ntpts, dtype=float)

        # If user didn't choose t_index, pick 5 random timepoints
        if t_index is None:
            n_show = 5 if len(yearvec) > 5 else len(yearvec)
            t_index = np.random.choice(len(yearvec), size=n_show, replace=False)

        # Create or reuse figure
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = plt.subplots(n_rows, n_cols, **fig_kw)
                axs = sc.promotetolist(axs)
            else:
                axs = sc.promotetolist(fig.axes)
            for ax in axs[len(flat):]:
                ax.set_visible(False)

            # Plot
            for ax, (key2, arr2) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    lab = f"{yearvec[tidx]:.3f}" if (tidx < len(yearvec)) else f"t={tidx}"
                    ax.bar(np.arange(self.nags), arr2[tidx,:], label=lab, **plot_kw)
                ax.set_xticks(range(self.nags))
                ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(key2)
                ax.legend()

            sc.figlayout(fig=fig)

        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Create a "waterfall" style plot, each row in Y dimension is a time point, 
        and the X dimension is the histogram by age.

        This can reveal how the distribution changes over time.

        Args:
            key (str): optionally specify a subset of results
            max_timepoints (int): limit how many time slices to show
            fig (Figure): optionally reuse a figure
            style (str): plotting style
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde

        # Flatten results
        flat = self.results.flatten()
        if 'yearvec' in flat:
            flat.pop('yearvec')

        if key is not None:
            # Filter
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        # Setup figure
        n_plots  = len(flat)
        fig_kw   = sc.mergedicts(dict(figsize=(10,5)), fig_kw)
        plot_kw  = sc.mergedicts(dict(lw=2, y_scaling=1.0), plot_kw)
        y_scaling = plot_kw.pop('y_scaling')

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = plt.subplots(1, n_plots, **fig_kw)
                if n_plots == 1:
                    axs = [axs]
            else:
                axs = sc.promotetolist(fig.axes)

            for ax, (thiskey, arr2) in zip(axs, flat.items()):
                # For timepoints
                nt = arr2.shape[0]
                if nt <= max_timepoints:
                    t_indices = np.arange(nt)
                else:
                    t_indices = np.linspace(0, nt-1, max_timepoints, dtype=int)

                # Attempt waterall
                for idx, tid in enumerate(t_indices):
                    coldata = arr2[tid, :]  # the distribution over age bins
                    # We'll do a quick "fake" sampling from the distribution
                    total_count = coldata.sum()
                    if total_count <= 1e-9:
                        # If the distribution is zero, skip
                        continue
                    p = coldata / total_count
                    n_to_sample = max(10, self.nags * 100)
                    # Weighted sample
                    age_samples = np.random.choice(self.age_bin_centers, size=n_to_sample, p=p)
                    k = gaussian_kde(age_samples)
                    xcoords = self.age_bin_centers
                    yvals = k(xcoords)
                    yvals = yvals / yvals.max() + y_scaling*idx
                    ax.fill_between(xcoords, y_scaling * idx, yvals, alpha=0.2)
                    # Also do a bar-based approach
                    barvals = (coldata / coldata.max()) + y_scaling*idx
                    ax.bar(xcoords, barvals - (y_scaling*idx), bottom=y_scaling*idx, width=1, alpha=0.3)

                ax.set_title(thiskey)
                ax.set_xlabel("Age bin center")
                ymin = 0.0
                ymax = y_scaling * (len(t_indices) + 1)
                ax.set_ylim([ymin, ymax])
                ytickvals = np.arange(len(t_indices))
                ax.set_yticks(ytickvals*y_scaling)
                ax.set_yticklabels([str(i) for i in t_indices])

            sc.figlayout(fig=fig)
        return fig


# ------------------------------------------------------------------------
# states_consistency_monitor
# ------------------------------------------------------------------------

class states_consistency_monitor(Monitor):
    """
    A simple monitor to check that certain states are mutually exclusive (etc.).
    Example: for debugging or verifying a disease's boolean states.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        """
        Usually analyzers store data in update_results().
        Here we just call apply().
        """
        return self.apply(sim)

    def apply(self, sim):
        """
        Check for collisions among states typically used by a hypothetical 
        "typhoid" disease module. This is just a demonstration. Adjust or remove
        for your own usage.
        """

        # Example: sim.diseases.typhoid must be present
        # If your simulation does not have a disease named "typhoid", remove or rename this part
        if not hasattr(sim.diseases, 'typhoid'):
            return  # no check possible, skip

        typ = sim.diseases.typhoid

        # Example: check that certain boolean states can't happen at once
        # This code is purely illustrative
        # If your states differ, remove or modify these checks
        mut_exc_1 = ~(
            typ.unexposed &
            typ.susceptible &
            typ.prepatent &
            typ.acute &
            typ.subclinical &
            typ.chronic &
            typ.recovered
        ).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed   & typ.infected).any()

        if not mut_exc_1:
            raise ValueError("Individual Boolean States (unexposed, susceptible, etc.) are not mutually exclusive.")
        if not mut_exc_2:
            raise ValueError("States symptomatic and asymptomatic are not mutually exclusive.")
        if not mut_exc_3:
            raise ValueError("States susceptible and infected are not mutually exclusive.")
        if not mut_exc_4:
            raise ValueError("States unexposed and infected are not mutually exclusive.")

        # Check collectively exhaustive
        # e.g. everyone is either in one of these states or dead
        coll_exh = (
            typ.unexposed | typ.susceptible | typ.prepatent |
            typ.acute | typ.subclinical | typ.chronic | typ.recovered |
            sim.people.dead
        ).all()
        if not coll_exh:
            raise ValueError("The listed states are not collectively exhaustive. Some persons do not match any of them.")

        # For the final pass/fail
        checks = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checks.all():
            self.success = False
        return
