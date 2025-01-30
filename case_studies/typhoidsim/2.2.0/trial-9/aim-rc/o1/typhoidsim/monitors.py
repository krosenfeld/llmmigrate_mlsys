"""
Define "passive" observation methods (monitors) that do not interfere with the
course of a disease or with a simulation.

These classes are derived from starsim's Analyzer because they need to be executed
in a specific part of the simulation workflow.

---------------------------------------------------------------------
Refactored to rely solely on starsim components without external modules.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


##############################################################################
# Helper functions (replacing typhoidsim.utils references)
##############################################################################

def generate_age_bin_labels(age_bins):
    """
    Generate human-readable labels for age bins.

    For example, if age_bins=[0,5,10,20], returns ['0-5','5-10','10-20'].
    """
    labels = []
    for i in range(len(age_bins) - 1):
        labels.append(f"{age_bins[i]}-{age_bins[i+1]}")
    return labels


def get_attr_vals(sim, path_tuple, attrname):
    """
    Retrieve attribute values from nested attributes in the sim object.

    Example:
    Suppose path_tuple is ("diseases", "typhoid"), and attrname = "infected",
    then we return sim.diseases.typhoid.infected.
    """
    obj = sim
    for step in path_tuple:
        obj = getattr(obj, step)
    vals = getattr(obj, attrname)
    return vals


##############################################################################
# Base class for monitors
##############################################################################

class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    This class can be used to define monitors that record states, compute
    summary stats, or perform other analyses on the sim at each step (or at
    specified intervals). The main difference between a monitor and other
    analyzers is conceptual: monitors do not intervene or affect the course
    of simulation, but simply track results.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("Plotting not implemented in this monitor.")

    def to_df(self):
        raise NotImplementedError("DataFrame export not implemented in this monitor.")


##############################################################################
# histograms_by_age_sex_monitor
##############################################################################

class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, scale=1.0 to count each case as-is. For example, you might set
    this to an effective "sampling fraction" if you only observe a fraction of
    real events in the simulation.

    Args:
        age_bins (array): The edges of each age bin, e.g. [0,5,10,15,100].
        age_bin_labels (list): Optional list of labels for the bins.
        to_record (dict): A mapping from a label -> { path: ("attribute", ...), label: "some_label" }
        record_from (float): Year from which to start recording.
        record_until (float): Year until which to record.
        aggregate_sex (bool): Whether to aggregate (sum) all sexes.
        aggregate_time (str): An optional aggregator for time steps. E.g., "mean", "sum", "min", "max", "median", or "subsample".
        scaling (float): A scaling factor to multiply final counts. E.g. 0.6 if sensitivity is 60%.
        resampling_period (float): The time resolution (in sim units) at which to record data. E.g. if the sim has dt=1/52, you could make resampling_period=1 for annual sampling.
        name (str): The name for this monitor.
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

        # Internal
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
        self.attrname_to_stockname = dict()
        self.ti = 0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Decide how to handle time aggregation
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.pars.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Construct year vector for final outputs
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide whether to store every step or just aggregate at the end
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # The initial "stock" arrays will hold data at each sim step from record_from->record_until
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        # Figure out how many age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}

        # Default states, if none provided
        if self.to_record is None:
            # For demonstration or example, adapt as needed:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            # Example: also record "alive" from people
            states_of_interest.append("alive")
            path_dict = dict(path=("people",))
            self.to_record = {}
            for s in states_of_interest:
                if s == "alive":
                    self.to_record[s] = path_dict
                else:
                    self.to_record[s] = dict(path=("diseases","typhoid"))
            # End of defaults

        # Prepare the results
        for attrname, specs in self.to_record.items():
            attrpath = specs.get("path")
            if not attrpath:
                raise ValueError(f"Cannot record '{attrname}': 'path' is missing.")
            # dtype
            res_dtype = specs.get("dtype", float)

            # If attribute name starts with "ti", treat it as "new_<state>"
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)

            # We store them with prefix sexes or "b" if aggregate
            if self.aggregate_sex:
                sexes = ["b"]  # aggregated
            else:
                sexes = ["f", "m"]

            self.attrname_to_stockname[attrname] = attrlbl
            for sex in sexes:
                # "stock" results (for internal usage) have dimension: stock_ntpts x nags
                self.stocks += [
                    ss.Result(
                        name=self.name,
                        label=f"{sex}_{reslbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False
                    )
                ]
                # Final results: ntpts x nags
                self.results += [
                    ss.Result(
                        name=self.name,
                        label=f"{sex}_{reslbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True
                    )
                ]

        # Also store yearvec in final results
        self.results += [
            ss.Result(
                name=self.name,
                label="yearvec",
                shape=(self.ntpts,),
                dtype=float,
                scale=False
            )
        ]

        # Choose the record function based on sex aggregation
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Decide whether we'll keep sex-separate or aggregated """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Set the correct endpoints of the observation period recorded by this monitor
        based on the sim start/stop if not otherwise specified.
        """
        # default to entire sim if not provided
        simstart = sim.pars.start
        simend   = sim.pars.stop
        if self.record_from is None and self.record_until is None:
            self.record_from = simstart
            self.record_until = simend
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, simstart)
            stop_year = simend
            self.record_from = start_year
            self.record_until = stop_year
        elif self.record_from is None and self.record_until is not None:
            start_year = simstart
            stop_year = min(self.record_until, simend)
            self.record_from = start_year
            self.record_until = stop_year
        else:
            # user-specified from/until
            pass
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values separately in the 'stocks' structure.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) in the 'stocks' structure.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Count how many agents fall into each age bin for each state, separated by sex.
        If the attribute is prefixed by "ti", we interpret it as "occurs on the current timestep".
        """
        ti = sim.ti
        living = sim.people.alive
        males = sim.people.male & living
        femal = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # newly set at time ti
                f_uids = ((vals == ti) & femal).uids
                m_uids = ((vals == ti) & males).uids
            else:
                # boolean
                f_uids = (vals & femal).uids
                m_uids = (vals & males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Count how many agents fall into each age bin for each state, aggregated across sex.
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
        Sample and record data only every 'monitor_step' timesteps (if set).
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Always record data each step. We'll aggregate them at the end, e.g. via sum or mean.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Perform the final time aggregation along the 0th axis.
        e.g. for shape = (stock_ntpts, nags).
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)

        if self.agg_func is None:
            # "subsample" or no aggregator
            return vals

        # aggregator is sum/mean/min etc.
        downsampled_main = self.agg_func(reshaped_data, axis=1)
        if remainder != 0:
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            # stack if needed
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return downsampled_main

    def apply(self, sim):
        """
        Called each timestep; records a sample if within bounds of [record_from, record_until].
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Perform final aggregations and store them in self.results.
        """
        for stock_name in self.stocks:
            if stock_name == "timevec":
                continue
            self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()  # optional
        return

    def to_df(self):
        """
        Transform results to a pandas dataframe, with columns:
        label, x, age_bin_lb, age_bin_ub, age_bin_label, year
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                # skip, or treat separately
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot bar charts for the distribution in each age bin at different times.

        By default, picks a random sample of 5 time points to illustrate.

        Args:
            key (str): optional substring to match the results name
            t_index (int or array): which index(es) within yearvec to plot
            fig (Figure): an existing figure, else a new one
            style (str): the plotting style (e.g. 'fancy')
            fig_kw (dict): additional figure options
            plot_kw (dict): additional bar() or plot() options
        """
        flat = self.results.flatten()
        flat.pop("yearvec", None)
        if fig_kw is None:
            fig_kw = {}
        if plot_kw is None:
            plot_kw = {}

        yearvec = self.yearvec
        if t_index is None:
            # pick 5 random time points
            if len(yearvec) > 5:
                t_index = np.random.choice(len(yearvec), 5, replace=False)
            else:
                t_index = np.arange(len(yearvec))

        # filter keys
        if key:
            flat = {k: v for k, v in flat.items() if key in k}

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figs = default_figsize * figsize_factor
        fig_kw.setdefault("figsize", figs)
        plot_kw.setdefault("alpha", 0.2)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (k, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        x=np.arange(len(self.age_bin_centers)),
                        height=res[tidx, :],
                        label=f"{yearvec[tidx]:.2f}",
                        **plot_kw
                    )
                ax.set_xticks(np.arange(len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(k)
                ax.set_xlabel("Age bins")
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a "waterfall" style chart, showing how the distribution changes over time.

        This is an alternative visualization style. Not all users will need it.

        Args:
            key (str): substring to identify which result to plot
            max_timepoints (int): max number of timepoints to include
            fig (Figure): existing figure, else create
            style (str): 'fancy' or another style
            fig_kw (dict): figure creation args
            plot_kw (dict): additional plot args
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec", None)

        # optional key filter
        if key:
            flat = {k: v for k, v in flat.items() if key in k}

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figs = default_figsize * figsize_factor
        if fig_kw is None:
            fig_kw = {}
        fig_kw.setdefault("figsize", figs)
        if plot_kw is None:
            plot_kw = {}
        y_scaling = plot_kw.pop("y_scaling", 0.9)

        yearvec = self.yearvec
        nt = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, self.ntpts - 1, nt, dtype=int)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (k, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    # resample (fake approach for demonstration)
                    tot = data_ti.sum()
                    if tot <= 0:
                        continue
                    p = data_ti / tot
                    # sample 100 * nags random ages
                    sample_count = int(self.nags * 100)
                    # If any bin is negative or zero total, skip
                    if (p < 0).any():
                        continue
                    chosen = np.random.choice(self.age_bin_centers, size=sample_count, p=p)
                    kde = gaussian_kde(chosen)
                    kde_data = kde(self.age_bin_centers)
                    if kde_data.max() > 0:
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                    else:
                        kde_data = np.zeros_like(self.age_bin_centers)+y_scaling*idx

                    base = np.zeros_like(data_ti)+y_scaling*idx
                    ax.fill_between(self.age_bin_centers, base, kde_data, alpha=0.3)
                    ax.plot(self.age_bin_centers, kde_data, color='black', lw=1, alpha=0.7)
                    # also show bars
                    barvals = data_ti / data_ti.max()
                    ax.bar(self.age_bin_centers, barvals, bottom=base, alpha=0.3)

                # labels
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(nt))
                ax.set_yticklabels([f"{yearvec[t]:.2f}" for t in t_indices])
                ax.set_ylabel("Year")
                ax.set_title(k)

        sc.figlayout(fig=fig)
        return fig


##############################################################################
# states_consistency_monitor
##############################################################################

class states_consistency_monitor(Monitor):
    """
    A simple analyzer to track whether certain states remain consistent over time.

    By default, does not store results or produce a figure, but will raise an
    exception if states are inconsistent. For debugging or testing purposes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        This is purely an example/placeholder, adapt to your disease model.
        """
        if not hasattr(sim.diseases, 'typhoid'):
            # If your sim doesn't have a "typhoid" disease, skip
            return

        typ = sim.diseases.typhoid

        # Example checks for typhoid states
        # The states, e.g., unexposed, susceptible, prepatent, acute, etc. are placeholders
        # for the user to adapt as needed for their own model definitions.

        # 1. mutually exclusive states
        #   (1) unexposed & susceptible & prepatent & acute ... etc. must not overlap
        combo_1 = typ.unexposed & typ.susceptible & typ.prepatent & typ.acute & typ.subclinical & typ.chronic & typ.recovered
        mut_exc_1 = not combo_1.any()
        #   (2) symptomatic & asymptomatic must not overlap
        mut_exc_2 = not (typ.asymptomatic & typ.symptomatic).any()
        #   (3) susceptible & infected must not overlap
        mut_exc_3 = not (typ.susceptible & typ.infected).any()
        #   (4) unexposed & infected must not overlap
        mut_exc_4 = not (typ.unexposed & typ.infected).any()

        if not all([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4]):
            raise ValueError("Some states that should be mutually exclusive are not.")

        # 2. collectively exhaustive
        coll_exh_vector = (
            typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
            typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
        )
        coll_exh = coll_exh_vector.all()

        if not coll_exh:
            raise ValueError("The set of states are not collectively exhaustive.")

        return
