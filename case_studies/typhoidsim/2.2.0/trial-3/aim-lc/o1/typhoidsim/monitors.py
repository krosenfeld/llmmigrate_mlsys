"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are akin to analyzers in older versions of Starsim, but now
inherit directly from ss.Module to fit the current library structure.
They should be executed at specific points in the simulation workflow, but
do not alter it.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors) versus those
that can optionally take empirical data, perform additional calculations,
and potentially feed back into the simulation (interventions).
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
    Base class for passive measurement / observation processes.

    Monitors are "passive": they observe but do not modify the simulation state.
    They are typically executed at the same points in the workflow as other
    modules (like interventions or diseases), but only read from the sim
    rather than updating it.

    Args:
        period (float): Not used here by default; included for future expansion.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts running.
        """
        super().init_pre(sim)
        return

    def update_results(self):
        """
        Called at each timestep (or sometimes only at the end of the step),
        if needed. Default is no-op.
        """
        return

    def finalize_results(self):
        """
        Called after the simulation has finished running to finalize
        any calculations or aggregates.
        """
        return

    def apply(self, sim):
        """
        The main function for the monitor to observe the simulation state.
        Default is no-op. Usually provided or overridden by child classes.
        """
        return

    def step(self):
        """
        The standard step method for Starsim modules, which calls apply().

        By design, monitors do not modify the simulation, but they can read
        and store results. If the entire step's logic is done in apply(),
        this method simply invokes apply() if sim is linked.
        """
        if self.sim is not None:
            self.apply(self.sim)
        return

    def plot(self):
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a factor to adjust the number of cases for imperfect
    sampling/testing in the real world. For instance, in certain settings
    a 0.6*0.75 factor might be used to approximate 60% blood culture
    sensitivity and 75% healthcare-seeking, etc.

    By default, scaling=1.0, as if there is perfect sampling of the entire
    population.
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

        # Attributes set later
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

        # For final results
        self.results = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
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
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt)
            )

        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[0:-1] + self.age_bins[1:]) / 2.0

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
            # Also record whether agent is alive
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Will not be able to record {attrname} because 'path' is missing "
                    f"from the `to_record` configuration dictionary."
                )
            else:
                res_dtype = specs["path"] if "dtype" in specs else float
                if attrname.startswith("ti"):
                    attrlbl = attrname.replace("ti", "new")
                else:
                    attrlbl = f"n_{attrname}"
                reslbl = specs["label"] if "label" in specs else attrlbl
                self.attrname_to_stockname[attrname] = attrlbl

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
            ss.Result(
                self.name,
                f"yearvec",
                (self.ntpts,),
                dtype=float,
                scale=False,
                label=f"Calendar years (float representation)",
            ),
        ]

        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Decide how to record data, based on whether sexes are aggregated or separate.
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
        Set the observation window [record_from, record_until].
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = self.record_from if not (self.record_from < sim.pars.start) else sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = self.record_until if not (self.record_until > sim.pars.stop) else sim.pars.stop
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record for female/male separately.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated sexes (b = both).
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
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

    def _apply_aggregated_sexes(self, sim):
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

    def _default_sampling(self, sim):
        """
        For the case where we only sample at discrete intervals matching sim dt,
        or the user explicitly wants direct sampling without aggregation.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        For the case where we gather data each dt but only store/aggregate results
        after an interval (resampling_period).
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Perform the actual time aggregation, e.g. sum or mean, etc.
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

    def apply(self, sim):
        """
        Called in step() so that each monitor instance can record what's needed.

        Only records if sim.year is within [record_from, record_until].
        """
        if sim.year >= self.record_from and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def update_results(self):
        """
        Overloaded: called by the simulation engine at each step or at the end,
        but we do nothing special here except remain consistent with the library.
        """
        return

    def finalize_results(self):
        """
        Once the simulation has finished, finalize e.g. aggregator logic
        then copy data to self.results.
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
        Convert results to a pandas DataFrame.
        Each row is (time, age bin) with the recorded value.
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):  # By age group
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

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot bar distributions for a subset of timepoints.

        Args:
            key (str): If supplied, only plot results beginning with this key
            t_index (int): The user-supplied time index (or multiple). If None,
                           pick a random subset.
            fig: The figure handle
            style: The mpl style
            fig_kw (dict): Figure options
            plot_kw (dict): Plot options
        """
        flat = self.results.flatten()
        if 'yearvec' in flat:
            yearvec = flat.pop('yearvec')
        else:
            yearvec = self.yearvec

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)

        if t_index is None:
            if len(yearvec) > 2:
                t_index = np.random.choice(len(yearvec) - 1, 5, replace=False)
            else:
                t_index = [0]

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key) and k != "yearvec"}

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
                        np.arange(0, len(self.age_bin_centers)),
                        res[tidx, :],
                        **plot_kw,
                        label=f"t={yearvec[tidx]:.4f}",
                        alpha=0.2,
                    )
                    ax.set_xticks(np.arange(0, len(self.age_bin_centers)))
                    ax.set_xticklabels(self.age_bin_labels)

                title = getattr(res, 'label', k)
                ax.set_title(title)
                ax.set_xlabel('Age (years)')
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a 'waterfall' style plot for age distributions across time with
        kernel density estimation. Mostly for demonstration/visualization.

        Args:
            key (str): If supplied, only plot results beginning with this key.
            max_timepoints (int): cap on how many timepoints to include
            fig: existing figure
            style: plotting style
            fig_kw: figure options
            plot_kw: plot options
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        if 'yearvec' in flat:
            yearvec = flat.pop('yearvec')
        else:
            yearvec = self.yearvec

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, ntpts - 1, ntpts, dtype=int)
        y_scaling = plot_kw['y_scaling']

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (k, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    try:
                        # Weighted resampling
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
                            color='#2f72de',
                            alpha=0.3,
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_ti,
                            bottom=y_scaling * idx,
                            color='#2f72de',
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel('Year')
                title = getattr(res, 'label', k)
                ax.set_title(title)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A simple monitor to check consistency among disease states for debugging.

    This monitor ensures that certain states in the specified disease
    remain mutually exclusive or collectively exhaustive. It does NOT alter
    the simulation, but will raise errors if the states are found to
    overlap or omit valid states.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self):
        """
        Called automatically by the sim engine. Here we auto-call apply().
        """
        if self.sim is not None:
            self.apply(self.sim)
        return

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        """
        # Retrieve the "typhoid" disease object
        typ = sim.diseases.typhoid

        # Check various conditions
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
            raise ValueError(
                'Individual Boolean states (unexposed, susceptible, etc.) should be mutually exclusive but are not.'
            )
        if not mut_exc_2:
            raise ValueError(
                'States "symptomatic" and "asymptomatic" should be mutually exclusive but are not.'
            )
        if not mut_exc_3:
            raise ValueError(
                'States "susceptible" and "infected" should be mutually exclusive but are not.'
            )
        if not mut_exc_4:
            raise ValueError(
                'States "unexposed" and "infected" should be mutually exclusive but are not.'
            )

        # Check collectively exhaustive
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
            raise ValueError(
                'Disease states should be collectively exhaustive, but at least one agent does not match any state.'
            )

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return

    def finalize_results(self):
        """
        Optionally finalize or summarize states if needed. Here, just pass.
        """
        super().finalize_results()
        return
