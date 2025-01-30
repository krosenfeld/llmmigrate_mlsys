"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes were originally derived from starsim's "Analyzer" class because
they need to be executed in a specific part of the simulation workflow. As of
the latest starsim updates, "Analyzer" no longer exists as a built-in. Hence
we inherit from starsim's "Module" class and implement the same logic in the
"step()" and "finalize()" methods to maintain compatibility.

This module exists to emphasize a functional distinction between classes that
only subsample and/or aggregate simulated data (monitors), and classes that can
optionally take empirical data as input, perform additional calculations, and be
used as "components" or "steps" in an optimization process.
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

    Previously inherited from ss.Analyzer in older versions of starsim; now
    inherits from ss.Module for compatibility with the updated library.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts, used for any needed initialization.
        """
        super().init_pre(sim)
        return

    def step(self, sim):
        """
        Called on each simulation step. By default, does nothing; override in derived classes.
        """
        pass

    def finalize(self):
        """
        Called after the simulation has concluded, used for any final calculations or processing.
        """
        pass

    def plot(self):
        """
        Optionally create any custom plots for this monitor. Not implemented by default.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Optionally export data from this monitor as a Pandas dataframe. Not implemented by default.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance, in some simulations, a value of 0.6 * 0.75 * reporting_rate
    might be used, reflecting 60% blood culture sensitivity, 75% health care seeking,
    etc. By default, scaling=1.0, as if we had perfect sampling of the whole population.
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

        # Age bin info
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        # Recording config
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling

        # Aggregation config
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Internal state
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

        # For storing results:
        self.stocks = ss.Results(self.name)

        return

    def init_pre(self, sim):
        """
        Handle initialization before the simulation starts.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Setup possible aggregation functions
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None,
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Create the yearvec
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt)
            )

        self.nags = len(self.age_bins) - 1  # number of age groups

        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Setup default "to_record" if None
        if self.to_record is None:
            states_of_interest = [
                "ti_infected",
                "infected",
                "ti_prepatent",
                "prepatent",
                "ti_acute",
                "acute",
                "ti_subclinical",
                "subclinical",
                "ti_chronic",
                "chronic",
                "ti_recovered",
                "recovered",
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            self.to_record.update(dict(alive=dict(path=("people",))))

        # Create results to store
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record '{attrname}' because 'path' is missing in the `to_record` config."
                )
            res_dtype = specs["path"] if "dtype" in specs else float
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            # If aggregating sex, just store single set of arrays for 'b' (both)
            if self.aggregate_sex:
                sexes = ["b"]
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

        self.results += [
            ss.Result(self.name, "yearvec", (self.ntpts,), dtype=float, scale=False, label="Calendar years")
        ]

        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Set up the correct record and apply functions based on whether sexes are aggregated.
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
        Set the observation endpoints for this monitor based on the sim's start/stop.
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = (
                self.record_from if not self.record_from < sim.pars.start else sim.pars.start
            )
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = (
                self.record_until if not self.record_until > sim.pars.stop else sim.pars.stop
            )
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Internal function to record data for female/male separately.
        """
        ti = sim.t.ti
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

    def _apply_aggregated_sexes(self, sim):
        """
        Internal function to record data aggregating both sexes together.
        """
        ti = sim.t.ti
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

    def _default_sampling(self, sim):
        """
        If no time aggregation is used, sample each step if it matches desired observation interval.
        """
        if (sim.t.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        If time aggregation is used, gather data every step, but the final sets are aggregated.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Use the chosen time aggregation method (e.g., mean, sum, etc.) to collapse time steps.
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

    def step(self, sim):
        """
        Called at each simulation step; record any data if within the observation interval.
        """
        if sim.t.now("year") >= self.record_from and (sim.t.now("year") <= self.record_until):
            self.sample(sim)
        return

    def finalize(self):
        """
        Called at the end of the simulation; finalize result arrays and store them in self.results.
        """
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
        Transform results to a pandas dataframe.
        """
        # Note: Exports year bin info; can be helpful in further analyses or calibration
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                break
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style="fancy", fig_kw=None, plot_kw=None):
        """
        Plot multiple histograms from the results, across different timepoints.
        """
        flat = self.results.flatten()
        flat.pop("yearvec", None)
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2}, plot_kw)

        yearvec = self.yearvec
        if t_index is None:
            # Pick 5 random time points to plot
            if len(yearvec) <= 2:
                return None  # Not enough data to plot
            chosen = min(len(yearvec) - 2, 5)
            t_index = np.random.choice(len(yearvec) - 2, chosen, replace=False)

        with sc.options.with_style(style):
            if key is not None:
                to_remove = []
                for k in flat.keys():
                    if not k.startswith(key):
                        to_remove.append(k)
                for rm in to_remove:
                    flat.pop(rm, None)

            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        np.arange(0, len(self.age_bin_centers)),
                        res[tidx, :],
                        **plot_kw,
                        label=f"t={yearvec[tidx]:0.4f}",
                        alpha=0.2,
                    )
                    ax.set_xticks(np.arange(0, len(self.age_bin_centers)))
                    ax.set_xticklabels(self.age_bin_labels)

                title = getattr(res, "label", res_key)
                ax.set_title(title)
                ax.set_xlabel("Age (years)")
                ax.legend()
            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style="fancy", fig_kw=None, plot_kw=None):
        """
        Plot a "waterfall" style visualization of how some recorded metric changes
        over time with respect to age, using kernel density estimates.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec", None)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw)

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw["y_scaling"]

        with sc.options.with_style(style):
            if key is not None:
                to_remove = []
                for k in flat.keys():
                    if not k.startswith(key):
                        to_remove.append(k)
                for rm in to_remove:
                    flat.pop(rm, None)

            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    try:
                        # Approximate a distribution from the age centers
                        resamples = np.random.choice(
                            self.age_bin_centers,
                            size=self.nags * 100,
                            p=data_ti / data_ti.sum(),
                        )
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_ti = data_ti / data_ti.max()
                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling * idx,
                            kde_data,
                            color="#2f72de",
                            alpha=0.3,
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_ti,
                            bottom=y_scaling * idx,
                            color="#2f72de",
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(self.age_bin_centers, kde_data, color="black", alpha=0.7)
                    except:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel("Year")
                title = getattr(res, "label", res_key)
                ax.set_title(title)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A simple monitor to check that certain states are mutually exclusive
    and collectively exhaustive.

    Used for debugging purposes, especially when implementing disease states
    that should never overlap.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def step(self, sim):
        """
        Called each simulation step to check for any state violations.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive states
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
            raise ValueError("States that should be mutually exclusive appear to overlap (#1).")

        if not mut_exc_2:
            raise ValueError("States that should be mutually exclusive appear to overlap (symptoms).")

        if not mut_exc_3:
            raise ValueError("States Susceptible and Infected are overlapping but should not.")

        if not mut_exc_4:
            raise ValueError("States Unexposed and Infected are overlapping but should not.")

        # Collectively exhaustive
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
            raise ValueError("States are not collectively exhaustive; a gap was found.")

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return

    def finalize(self):
        """
        Called after the sim finishes; no special actions needed here.
        """
        super().finalize()
        return
