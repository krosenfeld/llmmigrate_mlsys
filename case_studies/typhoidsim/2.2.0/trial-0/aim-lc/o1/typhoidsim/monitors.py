"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes were previously derived from starsim's "Analyzer," but have been
refactored here to derive from starsim's "Module" class to maintain compatibility
with the current starsim library architecture. They must still execute at a
specific point in the simulation workflow, so they remain functionally equivalent
to analyzers.

In practice, these classes only record or observe data (i.e., do not alter it),
so are considered "monitors."

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data ("monitors"), and
classes that can optionally take as input empirical data and perform additional
calculations or be used in an optimization.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Module):
    """
    Base class for passive measurements / observation processes.

    The main logic occurs in the "step()" method, which records or samples data
    from the sim without altering it. Derived classes must implement any
    additional functionality needed, such as final aggregations in "finalize()",
    or custom "plot()" and "to_df()" methods if required.

    Args:
        period (float/int): if provided, the time between observations (not used by default).
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the main simulation run begins. Typically used to set up
        data structures used for recording. Overridden by child classes.
        """
        super().init_pre(sim)
        return

    def step(self):
        """
        Called on each simulation step to sample or record data. Child classes
        must implement their own logic here (if needed). By default, no action.
        """
        return

    def finalize(self):
        """
        Called after the main simulation loop is complete to finalize or
        aggregate any recorded data before results are used. Overridden by child
        classes. By default, no action.
        """
        super().finalize()
        return

    def plot(self):
        """
        Optional: define how to plot monitor results after the sim is run. Must be
        implemented by child classes if needed.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Optional: define how to export monitor results to a DataFrame. Must be
        implemented by child classes if needed.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a factor to adjust the number of cases (e.g., for imperfect
    testing coverage in the real world). By default scaling = 1.0, as if
    perfect sampling of the entire population.

    Args:
        age_bins (list/array): bin edges for histograms.
        age_bin_labels (list): labels for each age bin (optional).
        to_record (dict): which attributes/states should be recorded. By
            default, common states from "diseases.typhoid" plus "people.alive."
        record_from (float): earliest simulation year to record.
        record_until (float): latest simulation year to record.
        aggregate_sex (bool): if True, aggregate results across M/F.
        aggregate_time (str): how to aggregate over time. Can be "mean", "sum",
            etc., or None to store on each step.
        scaling (float): a scalar for adjusting recorded values.
        resampling_period (float): how often to record once aggregated, in sim time
            units. By default = None.
        name (str): name for the monitor.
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
            name=None,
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

        self.ti = 0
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

        # For storing intermediate or final results
        self.stocks = ss.Results(self.name)

        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Set up time-based aggregation
        self.set_observation_interval(sim)
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None,
        }
        if self.aggregate_time in set(aggregation_functions):
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # stock array must store all steps, then aggregate after
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[0:-1] + self.age_bins[1:]) / 2.0

        # Default states to record
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname} because 'path' is missing from the to_record configuration."
                )

            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            # Optionally parse dtype, though we typically store as float
            res_dtype = specs["path"] if "dtype" in specs else float

            if self.aggregate_sex:
                sexes = ["b"]  # b = both
            else:
                sexes = ["f", "m"]
            for sex in sexes:
                self.stocks += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        (self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    )
                ]
                # Also create final results
                self.results += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        (self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    )
                ]

        # Also store the time vector in final results
        self.results += [
            ss.Result(
                self.name,
                "yearvec",
                (self.ntpts,),
                dtype=float,
                scale=False,
                label="Calendar years (float representation)",
            )
        ]

        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Pick the "record" method and the internal "_apply" method based on whether we're aggregating sexes """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """ Set the correct endpoints of the observation period recorded by this monitor """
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

    def _record_fm(self, f_vals, m_vals, stock_name):
        """ Save female and male data separately """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """ Save aggregated data across both sexes """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self):
        """
        Logic that obtains data for each sex separately at each step and
        records them. Called from "sample()" each step if not aggregating sexes.
        """
        sim = self.sim  # always reference self.sim rather than argument
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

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

    def _apply_aggregated_sexes(self):
        """
        Logic that obtains data for both sexes together at each step and
        records them aggregated. Called from "sample()" if aggregate_sex is True.
        """
        sim = self.sim
        ti = sim.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self):
        """ Without aggregating over time, record on each step if it's time """
        sim = self.sim
        if sim.ti % self.monitor_step == 0:
            self._apply()
            self.ti += 1
        return

    def _aggregate_sampling(self):
        """ Store each step's data, but don't skip steps; final aggregation done at finalize() """
        self._apply()
        self.ti += 1
        return

    def step(self):
        """
        Called each sim step; record data if the current time is in the observation period.
        """
        sim = self.sim
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample()
        return

    def aggregate(self, vals):
        """
        For time-based aggregations (mean, sum, etc.), handle reshaping and
        applying self.agg_func. Used in finalize().
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def finalize(self):
        """
        Finalize step: aggregate over time if needed, then store final results
        in self.results for output.
        """
        # Copy from intermediate "stocks" to final "results"
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec

        super().finalize()
        return

    def to_df(self):
        """
        Convert final results to DF. Each row is a single (age bin, time).
        """
        # time vector from results
        df_list = []
        for res_name, arr in self.results.items():
            if res_name == "yearvec":
                continue
            # shape: (ntpts, nags)
            for ab_idx in range(arr.shape[1]):
                data_dict = {
                    "label": [res_name] * arr.shape[0],
                    "x": arr[:, ab_idx],
                    "age_bin_lb": [self.age_bins[ab_idx]] * arr.shape[0],
                    "age_bin_ub": [self.age_bins[ab_idx + 1]] * arr.shape[0],
                    "age_bin_label": [self.age_bin_labels[ab_idx]] * arr.shape[0],
                    "year": self.results["yearvec"][:],
                }
                df_list.append(pd.DataFrame(data_dict))
        df = pd.concat(df_list, axis=0).reset_index(drop=True)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        A simple bar plot: for selected time indices, we bar-plots the distribution
        over age bins for each attribute stored in results.

        Args:
            key (str): if provided, only plot results whose key includes this substring.
            t_index (list/int): which time steps to plot.
            fig (obj): optional figure to draw on.
            style (str): a Matplotlib or Sciris style.
            fig_kw (dict): passed to sc.getrowscols().
            plot_kw (dict): used for bar coloring, alpha, etc.
        """
        flat = self.results.flatten()
        flat.pop("yearvec", None)

        if key is not None:
            flat = {k: v for (k, v) in flat.items() if key.lower() in k.lower()}

        # Basic figure arrangement
        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "alpha": 0.2}, plot_kw)

        yearvec = self.results["yearvec"][:]
        if t_index is None:
            # pick up to 5 random time points
            n_avail = len(yearvec)
            n_pick = min(n_avail, 5)
            t_index = np.random.choice(n_avail, n_pick, replace=False)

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
                    bars = res[tidx, :]
                    ax.bar(
                        np.arange(len(self.age_bin_centers)),
                        bars,
                        label=f"t={yearvec[tidx]:.2f}",
                        **plot_kw,
                    )
                ax.set_xticks(np.arange(len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels)
                ax.set_xlabel("Age (years)")
                ax.set_title(getattr(res, "label", k))
                ax.legend()

            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Generate a "waterfall" style plot for visualizing how a distribution
        changes in time across age bins. This is mostly for demonstration or
        advanced debugging.

        See docstring in the original version for details.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec", None)
        if key is not None:
            flat = {k: v for (k, v) in flat.items() if key.lower() in k.lower()}

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw)
        y_scaling = plot_kw["y_scaling"]

        ntpts = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.results["yearvec"][:]

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (name, arr) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = arr[ti, :]
                    try:
                        # Resample or skip if sum is zero
                        if data_ti.sum() <= 0:
                            continue
                        pvals = data_ti / data_ti.sum()
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100, p=pvals)
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx

                        # Plot the bar and the KDE
                        ax.fill_between(
                            self.age_bin_centers, y_scaling * idx, kde_data, color="#2f72de", alpha=0.3
                        )
                        scaled_data_ti = (data_ti / data_ti.max()) if data_ti.max() else data_ti
                        ax.bar(
                            self.age_bin_centers,
                            scaled_data_ti,
                            bottom=y_scaling * idx,
                            color="#2f72de",
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(self.age_bin_centers, kde_data, color="black", alpha=0.7)
                    except Exception:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel("Year")
                ax.set_title(getattr(arr, "label", name))

            sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A diagnostic monitor that checks whether certain disease states in
    "diseases.typhoid" are mutually exclusive and/or collectively exhaustive.

    Raises an error if states are found that violate the desired constraints.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def step(self):
        """
        Each step, check the consistency of states. If any violation is found,
        raise an error. Essentially a debugging tool.
        """
        sim = self.sim
        if "typhoid" not in sim.diseases:
            return  # skip if no typhoid

        typ = sim.diseases.typhoid

        # Example checks for mutually exclusive states
        # 1) No agent should appear in more than one of unexposed, susceptible, prepatent, acute, ...
        mut_exc_1 = ~(
            typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
            typ.subclinical & typ.chronic & typ.recovered
        ).any()

        # 2) symptomatic vs asymptomatic
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()

        # 3) susceptible & infected
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()

        # 4) unexposed & infected
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError("Typhoid states should be mutually exclusive (set 1).")

        if not mut_exc_2:
            raise ValueError("Typhoid states should be mutually exclusive (symptomatic vs asymptomatic).")

        if not mut_exc_3:
            raise ValueError("Typhoid states should be mutually exclusive (susceptible vs infected).")

        if not mut_exc_4:
            raise ValueError("Typhoid states should be mutually exclusive (unexposed vs infected).")

        # Example check for collectively exhaustive
        coll_exh = (
            typ.unexposed |
            typ.susceptible |
            typ.prepatent |
            typ.acute |
            typ.subclinical |
            typ.chronic |
            typ.recovered |
            sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError("Typhoid states should be collectively exhaustive but are not.")

        # If any fail, set self.success to false
        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False

        return

    def finalize(self):
        """
        Called after run completes. Keep or raise an error if the checks failed
        to pass during the run. Typically, the first time they fail it will have
        raised an exception, so we might never reach here if an error was thrown.
        """
        super().finalize()
        return
