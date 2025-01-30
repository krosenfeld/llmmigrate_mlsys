"""
Define "passive" observation methods that do not interfere with the course of a
disease or with a simulation.

These classes are derived from starsim's Analyzer since they must be executed in
a specific part of the simulation workflow.

This module contains a base Monitor class (a type of Analyzer) and two examples
of monitors:
    1) histograms_by_age_sex_monitor: record binned counts by age and sex
    2) states_consistency_monitor: check mutually exclusive and collectively
       exhaustive states, primarily for debugging.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------
def generate_age_bin_labels(bins):
    """
    Given an array of bin edges, return labels corresponding to each bin.
    E.g., bins = [0, 10, 20] => labels = ["0-10", "10-20"].
    """
    labels = []
    for i in range(len(bins) - 1):
        low = bins[i]
        high = bins[i + 1]
        labels.append(f"{low}-{high}")
    return labels


def get_attr_vals(sim, path, attrname):
    """
    Retrieve the given attribute from the sim, e.g. (("diseases","typhoid"), "infected").
    If the path is ("people", ), it refers to sim.people; if it's ("diseases", "typhoid"),
    it refers to sim.diseases["typhoid"]. Then retrieve the attribute from that object.
    """
    obj = sim
    for p in path:
        # e.g., if path[0] = 'diseases', then obj = sim.diseases
        # if path[1] = 'typhoid', then obj = sim.diseases['typhoid']
        if p in obj.__dict__:  # e.g., sim has "people", module has "states", etc.
            obj = getattr(obj, p)
        elif isinstance(obj, dict) and p in obj:
            obj = obj[p]
        elif hasattr(obj, '__getitem__') and p in obj:  # e.g., ndict
            obj = obj[p]
        else:
            # fallback: attribute not found
            raise AttributeError(f"Path element '{p}' not found on object {obj}")
    vals = getattr(obj, attrname)
    return vals


# --------------------------------------------------------------------------
# Base monitor class
# --------------------------------------------------------------------------
class Monitor(ss.Analyzer):
    """
    Base class for passive measurements/observation processes.

    Subclasses should implement the apply() and finalize_results() methods to:
    - record relevant metrics after each simulation timestep
    - perform any final transformations/aggregations at the end
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("This monitor does not implement a plot method.")

    def to_df(self):
        raise NotImplementedError("This monitor does not implement a to_df method.")


# --------------------------------------------------------------------------
# histograms_by_age_sex_monitor
# --------------------------------------------------------------------------
class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep, e.g. counts of
    infected agents in each age bin.

    By default, assumes perfect sampling (scaling=1.0). If real-world sampling
    is imperfect, specify scaling < 1.

    Args:
        age_bins (array): Edges for the age bins (e.g., [0,5,10,20])
        age_bin_labels (list): Labels for each bin (optional)
        to_record (dict): A dict of attributes to record, e.g.
            {
               "infected": {"path": ("diseases", "typhoid")},
               "ti_infected": {"path": ("diseases", "typhoid")}
            }
          The path is used to find the attribute in sim. By default, includes
          a standard set of states plus "alive" (from sim.people).
        record_from (float): Start year for the recording
        record_until (float): End year for the recording
        aggregate_sex (bool): If True, combine male/female
        aggregate_time (str): If "mean", "min", "max", "median", or "sum", then
            multiple timesteps are aggregated into the final result using that
            function. If "subsample" or None, store each timestep's result.
        scaling (float): Scale the histogram counts by this factor
        resampling_period (float): The interval in "year" units for aggregating or
            subsampling. If None, uses sim.dt by default.
        name (str): The label for this monitor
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

        # Internal monitoring setup
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Decide how to handle aggregation in time
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            # No specified aggregation => record each sim step
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt

        # Build the time axis for storing results
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # stock_ntpts: storing every dt so we can aggregate later
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Define default states if none provided
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected", "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic", "ti_recovered", "recovered"
            ]
            self.to_record = {state: {"path": ("people",)} for state in states_of_interest}
            # Override path for "infected"-like states, if they refer to a disease; user can define or update manually
            # but by default we assume sim.people
            self.to_record["alive"] = {"path": ("people",)}

        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Will not record {attrname} because 'path' is missing in `to_record` config."
                )

            # Derive label and shape
            res_dtype = specs.get("dtype", float)
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # For "aggregate_sex": single label, else separate for female (f) and male (m)
            if self.aggregate_sex:
                sexes = ["b"]  # both sexes combined
            else:
                sexes = ["f", "m"]

            # Create store arrays for raw (stock) and final results
            for sex in sexes:
                self.stocks += [
                    ss.Result(
                        name=self.name, label=f"{sex}_{reslbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype, scale=False
                    )
                ]
                self.results += [
                    ss.Result(
                        name=self.name, label=f"{sex}_{reslbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype, scale=True
                    )
                ]

        # Also store the "yearvec" within results
        self.results += [ss.Result(self.name, "yearvec", (self.ntpts,), dtype=float,
                                   scale=False, label="Calendar time")]

        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Decide how to record the data, depending on whether we combine sexes or not.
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
        Clip or define the observation start/end years to fit within the sim.
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = max(sim.pars.start, self.record_from)
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = min(sim.pars.stop, self.record_until)
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    # Two versions of record() for different sex-based logic
    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female (f) and male (m) values separately in the stock arrays.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values in the stock arrays.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Called each timestep to extract data for female and male separately.
        """
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_female = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                # people whose time of infection is exactly now (ti)
                f_uids = ((vals == ti) & living_female).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # boolean array
                f_uids = (vals & living_female).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Called each timestep to extract data for an aggregated representation
        (not split by sex).
        """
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

    # Methods for stepping
    def _default_sampling(self, sim):
        """
        For sub-sample or direct-sample approaches:
        store data only if we've reached a recordable step (matching Montior step).
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        For an approach that stores data for every dt, to be aggregated later.
        """
        self._apply(sim)
        self.ti += 1
        return

    def apply(self, sim):
        """
        Called each timestep. If within the observation window, record data.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def aggregate(self, vals):
        """
        Perform time-aggregation if aggregate_time is one of mean, min, max,
        median, sum, etc.
        """
        if self.aggregate_time is None:
            return vals
        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            main_agg = self.agg_func(reshaped_data, axis=1)
            if main_agg.shape[0] == self.ntpts:
                return main_agg
            leftover_agg = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([main_agg, leftover_agg[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def finalize_results(self):
        """
        At the end of the simulation, finalize results by aggregating if needed
        and copying over to the final results arrays.
        """
        for stock_name in self.stocks:
            if stock_name == "timevec":
                continue
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Transform final results to a pandas dataframe with columns:
        ['label','x','age_bin_lb','age_bin_ub','age_bin_label','year'].
        """
        dfs = []
        for res_name, arr in self.results.items():
            if res_name == "yearvec":
                continue
            # e.g. "m_n_infected" => arr shape (ntpts, nags)
            for ab_idx in range(arr.shape[1]):
                data_dict = {
                    "label": res_name,
                    "x": arr[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.results["yearvec"][:],
                }
                dfs.append(pd.DataFrame(data_dict))
        if len(dfs):
            df = pd.concat(dfs, axis=0).reset_index(drop=True)
        else:
            df = pd.DataFrame()
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot bar charts of the distribution across age bins at selected timepoints.

        Args:
            key (str): only plot results whose name starts with this key
            t_index (int/list): which time index(es) from yearvec to plot
            fig (Figure): if provided, plot into an existing figure
            style (str): Matplotlib style
            fig_kw (dict): passed to plt.subplots()
            plot_kw (dict): passed to plt.bar()
        """
        flat = self.results.flatten()
        flat.pop("yearvec", None)

        # Filter by key
        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        # Basic figure config
        n_res = len(flat)
        fig_kw = sc.mergedicts(dict(figsize=(8, 6)), fig_kw)
        plot_kw = sc.mergedicts(dict(alpha=0.5), plot_kw)

        yearvec = self.results["yearvec"][:]
        if t_index is None:
            # sample up to 5 random time points
            if len(yearvec) > 5:
                t_index = sorted(np.random.choice(range(len(yearvec)), 5, replace=False))
            else:
                t_index = list(range(len(yearvec)))
        elif isinstance(t_index, int):
            t_index = [t_index]

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n_res, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                for tidx in t_index:
                    if tidx >= len(yearvec):
                        continue
                    label_val = f"{yearvec[tidx]:.2f}"
                    ax.bar(np.arange(self.nags), arr[tidx, :],
                           label=label_val, **plot_kw)
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels, rotation=45, ha="right")
                ax.set_title(res_name)
                ax.legend()
            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Creates a "waterfall" style plot that attempts to show how the distribution
        over age evolves over time.

        Args:
            key (str): only plot results whose name starts with this key
            max_timepoints (int): max number of time points to plot
            fig (Figure): existing figure
            style (str): e.g. "fancy"
            fig_kw (dict): passed to plt.subplots()
            plot_kw (dict): additional style or config for the bars
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec", None)
        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        # Basic figure config
        n_res = len(flat)
        fig_kw = sc.mergedicts(dict(figsize=(8, 6)), fig_kw)
        plot_kw = sc.mergedicts(dict(lw=2, y_scaling=0.8), plot_kw)

        y_scaling = plot_kw.pop("y_scaling")
        yearvec = self.results["yearvec"][:]
        n_all = len(yearvec)
        ntpts = min(n_all, max_timepoints)
        t_indices = np.linspace(0, n_all - 1, ntpts, dtype=int)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n_res, nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                # each arr is shape (time, n_agebins)
                for idx, ti in enumerate(t_indices):
                    data_ti = arr[ti, :]
                    try:
                        # approximate random sampling from bins
                        # scale them to sum=1 for a discrete distribution
                        normvals = data_ti / data_ti.sum() if data_ti.sum() > 0 else data_ti
                        n_samples = max(1, self.nags * 50)
                        resamples = np.random.choice(self.age_bin_centers, size=n_samples, p=normvals)
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        if kde_data.max() > 0:
                            kde_data = (kde_data / kde_data.max()) + y_scaling * idx

                        # Bar chart
                        if data_ti.max() > 0:
                            data_ti_scaled = data_ti / data_ti.max()
                            ax.bar(self.age_bin_centers, data_ti_scaled,
                                   bottom=y_scaling * idx, alpha=0.3, color="navy", edgecolor="white")
                        # Outline from KDE
                        ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, color='skyblue', alpha=0.3)
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age")
                ax.set_yticks(y_scaling * np.arange(ntpts))
                ax.set_yticklabels([f"{yearvec[t]:.2f}" for t in t_indices])
                ax.set_ylabel("Time index -> Year")
                ax.set_title(res_name)
            sc.figlayout(fig=fig)
        return fig


# --------------------------------------------------------------------------
# states_consistency_monitor
# --------------------------------------------------------------------------
class states_consistency_monitor(Monitor):
    """
    Analyzer for verifying that certain states (e.g., 'infected', 'susceptible')
    remain mutually exclusive and collectively exhaustive, mainly for debugging.

    For example, one might check that "susceptible" and "infected" do not overlap,
    or that all agents must be in any one of these states, or are dead, etc.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def apply(self, sim):
        """
        Called each timestep (or as scheduled) to check state consistency.
        For real usage, you'd implement your actual states logic here.
        """
        # Example placeholders for demonstration:
        # Typically, you'd adapt this to your specific disease states or
        # module logic.
        # If states are "susceptible" and "infected", ensure no overlap, etc.

        # Suppose we have a "typhoid" disease in sim.diseases, named "typhoid"
        if 'typhoid' in sim.diseases:
            typ = sim.diseases.typhoid
            # Example checks:
            # 1) infected & susceptible can't overlap
            # 2) sum of all states is collectively exhaustive
            # (just an example, adjust to real states)
            both = typ.susceptible & typ.infected
            if both.any():
                raise ValueError(
                    "State overlap: some agents are both susceptible and infected."
                )
            all_states = typ.susceptible | typ.infected | sim.people.dead
            if not all_states.all():
                raise ValueError(
                    "Not collectively exhaustive: some agents are neither susceptible, infected, nor dead."
                )

        return

    def finalize_results(self):
        """
        If needed, finalize or store any results from the consistency checks.
        """
        super().finalize_results()
        return

    def update_results(self, sim):
        """
        Called automatically after each timestep, triggering apply().
        """
        self.apply(sim)
        return

    def to_df(self):
        """
        Optional: return a summary of the consistency checks, e.g. times an error was found.
        """
        df = pd.DataFrame({"success": [self.success]})
        return df

    def plot(self):
        """
        Not implemented: states consistency is typically pass/fail rather than numeric data.
        """
        raise NotImplementedError("No plotting needed for states_consistency_monitor.")
