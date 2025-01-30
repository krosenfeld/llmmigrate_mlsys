"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers anyway because they need
to be executed in a specific part of the simulation workflow.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take empirical data as input, perform additional
calculations, and be used as "components" or "steps" in an optimization process.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.
    These analyzers do not alter simulation outcomes, but they do collect
    and store data for subsequent analysis.

    Args:
        period (float): if defined, the time interval over which to record data
                        (not all monitors use this).
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the simulation begins:
         - Configure any standard or prerequisite information
         - Create data structures for storing results
        """
        super().init_pre(sim)
        return

    def plot(self):
        """
        Provide a simple interface for plotting collected data.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Export results as a DataFrame.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, the entire simulation range is recorded. The user can specify
    a time-interval for resampling (e.g. monthly, quarterly, etc.). Histograms
    are stored by age bin and (optionally) sex or combined sexes. The recorded
    variables of interest ("to_record") point to module states or People
    states (e.g., "infected", "acute", "alive", etc.)

    Args:
        age_bins (array): array of boundaries defining consecutive age intervals
        age_bin_labels (list): labels for age bins
        to_record (dict): dictionary of states to be recorded, e.g.:
            {
                'infected': {'path': ('diseases','typhoid'), 'label': 'Infected'}
                ...
            }
        record_from (float): the start time in simulation years to record from
        record_until (float): the end time in simulation years to record until
        aggregate_sex (bool): if True, sexes are combined; else, separate
        aggregate_time (str): if set, an aggregation function name for the time dimension, e.g. "sum" or "mean"
        scaling (float): factor to multiply final histograms by (e.g. for imperfect detection)
        resampling_period (float): used if aggregate_time is not None
        name (str): label for this monitor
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
        # Age binming settings
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None
        self.nags = None

        # Recording config
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.scaling = scaling
        self.resampling_period = resampling_period

        # Internally used variables
        self.ti = 0             # time index for storing data
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None       # Number of timepoints/records
        self.yearvec = None
        self.stock_ntpts = None # For internal "stock" arrays
        self.agg_func = None
        self.sample = None
        self._apply = None

        # For storing results
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts. We configure:
         - The observation interval (record_from, record_until)
         - The aggregator (if specified) for time-based condensing
         - The age bins
         - The states to record
         - The shapes of results arrays
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Map from user-supplied aggregator name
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
            self.monitor_step = 1.0
            self.monitor_period = sim.dt

        # The year vector for storing our data
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # If no aggregator, or aggregator="subsample", we simply store each time step
        # Otherwise, we store fully-resolved data in "stocks" and then aggregate at finalize
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        # Age bin setup
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Default states: track typical Typhoid states plus "alive"
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            self.to_record = {st: {"path": ("diseases", "typhoid")} for st in states_of_interest}
            # Also track "alive", which is in People
            self.to_record["alive"] = {"path": ("people", )}

        # Create a mapping from attrname to final result name
        self.attrname_to_stockname = dict()

        # Prepare the final structure for the results
        # For each to_record attribute, create "stock" arrays and "results" arrays
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} because 'path' is "
                                 f"missing in the to_record configuration.")
            # Decide on the result label
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl
            # Dtype for the result
            res_dtype = specs.get("dtype", float)

            # For sexes: either "f"/"m" if not aggregated, or just "b" if aggregated
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                # Large arrays for immediate storage (stocks)
                self.stocks += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    )
                ]
                # Arrays for final results after optional aggregation
                self.results += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    )
                ]

        # Also store a time vector in final results
        self.results += [
            ss.Result(
                self.name,
                "yearvec",
                shape=(self.ntpts,),
                dtype=float,
                scale=False,
                label="Calendar years (float representation)",
            )
        ]

        # Final step: define the record() function and the apply() function
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """Select which function should be used for recording sex-specific or aggregated data."""
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Ensure record_from and record_until fall within the simulation start/end,
        if not originally specified or if out of bounds.
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = self.record_from if self.record_from >= sim.pars.start else sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = self.record_until if self.record_until <= sim.pars.stop else sim.pars.stop
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female/male values into the results store (the "stocks").
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes combined) values into the results store (the "stocks").
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        For each tracked state, figure out how many females and how many males
        belong to that state, binned by age.
        """
        ti = sim.ti
        living = sim.people.alive
        living_males = sim.people.male & living
        living_femal = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_femal).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_femal).uids
                m_uids = (vals & living_males).uids

            # Count by age bin
            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        For each tracked state, figure out how many (all sexes) belong to that state, binned by age.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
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
        For sub-sampling or direct sampling: if the current time index mod monitor_step == 0,
        record the data. Each time step in yearvec maps 1-1 to the final results.
        """
        if (sim.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        For aggregator usage: always record to "stock" arrays, and aggregate at finalize.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        For a given 2D array [stock_ntpts, nags], apply time aggregator (sum, mean, etc.)
         to compress from self.stock_ntpts to self.ntpts.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, int(self.monitor_step), self.nags)

        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def apply(self, sim):
        """
        Called by the simulation each timestep for an Analyzer to record data.
        If the current sim year is within record_from, record_until, sample data.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Once the simulation finishes, we compress (if aggregated) from the "stocks" arrays
        to the final "results" arrays, and store the final yearvec.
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
        Transform the final results to a pandas DataFrame for further analysis.
        Each row corresponds to a combination of (timepoint, age bin).
        """
        dfs = []
        for res_name, res_val in self.results.items():
            if res_name == "yearvec":
                continue  # skip the time vector
            for ab_idx in range(res_val.shape[1]):  # For each age bin
                data = {
                    "label": res_name,
                    "x": res_val[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Generate a quick barplot for the data at selected time indices.

        Args:
            key (str): optional filter to match result keys
            t_index (int or list): the time index/indices to compare
            fig (Figure): if non-None, draw onto existing figure
            style (str): e.g. 'fancy' or None
            fig_kw (dict): figure creation arguments
            plot_kw (dict): bar plot args
        """
        flat = self.results.flatten()
        # Remove the yearvec
        flat.pop('yearvec', None)

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'alpha': 0.2}, plot_kw)

        yearvec = self.yearvec
        if t_index is None:
            # pick 5 random time points
            t_index = np.random.choice(len(yearvec) - 1, 5, replace=False)

        with sc.options.with_style(style):
            if key:
                flat = {k: v for k, v in flat.items() if key in k.lower()}

            # Create subplots
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (rkey, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        x=np.arange(len(self.age_bin_centers)),
                        height=res[tidx, :],
                        label=f"t={yearvec[tidx]:.4f}",
                        **plot_kw
                    )
                    ax.set_xticks(np.arange(len(self.age_bin_centers)))
                    ax.set_xticklabels(self.age_bin_labels)
                title = getattr(res, 'label', rkey)
                ax.set_title(title)
                ax.set_xlabel("Age bin")
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall or "stacked" style visualization that shows how
        distributions over age bins vary across multiple timepoints.

        Args:
            key (str): optional filter for which results to plot
            max_timepoints (int): how many timepoints to plot at maximum
            fig (Figure): optional figure handle
            style (str): 'fancy' or otherwise
            fig_kw (dict): passed to plt.subplots()
            plot_kw (dict): modifies aesthetics (e.g. color, alpha)
        """
        from scipy.stats import gaussian_kde
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        ntpts = self.ntpts if self.ntpts < max_timepoints else max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw['y_scaling']

        with sc.options.with_style(style):
            if key:
                flat = {k: v for k, v in flat.items() if key in k.lower()}

            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (rkey, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    try:
                        # Weighted random sample from the age bin centers
                        if data_ti.sum() > 0:
                            weights = data_ti / data_ti.sum()
                            sample_size = self.nags * 100
                        else:
                            weights = np.ones_like(data_ti) / len(data_ti)
                            sample_size = 1
                        resamples = np.random.choice(self.age_bin_centers, size=sample_size, p=weights)

                        kde = gaussian_kde(resamples)
                        kde_vals = kde(self.age_bin_centers)
                        kde_vals = kde_vals / kde_vals.max() + y_scaling * idx

                        # Also a bar showing these data
                        data_ti_normed = (data_ti / data_ti.max()) if data_ti.max() else data_ti
                        ax.fill_between(
                            self.age_bin_centers, y_scaling * idx, kde_vals,
                            color='#2f72de', alpha=0.3
                        )
                        ax.bar(
                            self.age_bin_centers, data_ti_normed,
                            bottom=y_scaling * idx,
                            color='#2f72de', alpha=0.3, edgecolor="white"
                        )
                        ax.plot(self.age_bin_centers, kde_vals, color='black', alpha=0.7)
                    except:
                        pass
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel('Year')
                title = getattr(res, 'label', rkey)
                ax.set_title(title)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A debug-type monitor to check that certain states remain mutually exclusive
    and collectively exhaustive. Example: a disease model might require that each
    agent always be in exactly one state from a set of states (susceptible,
    infected, recovered, etc.). If an agent is found to be in multiple states that
    should be exclusive, or found in none, an error is raised.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        """
        Called automatically by the simulation after each timestep. We delegate
        to self.apply(sim) to perform the checks.
        """
        return self.apply(sim)

    def apply(self, sim):
        """
        On each call, ensure the sets of states are as expected. If any check fails,
        raise an exception.
        """
        typ = sim.diseases.typhoid

        # e.g. check states that must be mutually exclusive
        mut_exc_1 = ~(
            typ.unexposed
            & typ.susceptible
            & typ.prepatent
            & typ.acute
            & typ.subclinical
            & typ.chronic
            & typ.recovered
        ).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError("Individual Boolean States should be mutually exclusive but are not.")

        if not mut_exc_2:
            raise ValueError("States Symptomatic and Asymptomatic should be mutually exclusive but are not.")

        if not mut_exc_3:
            raise ValueError("States Susceptible and Infected should be mutually exclusive but are not.")

        if not mut_exc_4:
            raise ValueError("States Unexposed and Infected should be mutually exclusive but are not.")

        # collectively exhaustive
        coll_exh = (
            typ.unexposed
            | typ.susceptible
            | typ.prepatent
            | typ.acute
            | typ.subclinical
            | typ.chronic
            | typ.recovered
            | sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError("Boolean States should be collectively exhaustive but are not.")

        checks = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checks.all():
            self.success = False  # If we get here, a ValueError was already raised
        return
