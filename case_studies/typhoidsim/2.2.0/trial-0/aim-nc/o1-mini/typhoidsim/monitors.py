
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers to ensure they are
executed in a specific part of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take empirical data as input and
perform additional calculations, potentially being used as "components"
or "steps" in an optimization process.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu

__all__ = ["StatesConsistencyMonitor", "HistogramsByAgeSexMonitor"]


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float, optional): Observation period.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period

    def init_pre(self, sim):
        """Pre-initialization steps before the simulation starts."""
        super().init_pre(sim)

    def plot(self):
        """Plot results. To be implemented by subclasses."""
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """Convert results to a pandas DataFrame. To be implemented by subclasses."""
        raise NotImplementedError(tyd.sorry_mssg)


class HistogramsByAgeSexMonitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases for imperfect sampling/testing
    in the real world. By default, scaling=1.0 assumes perfect sampling
    of the entire population.

    Args:
        age_bins (array-like, optional): Bins for age groups.
        age_bin_labels (list, optional): Labels for age bins.
        to_record (dict, optional): States to record.
        record_from (float, optional): Start year for recording.
        record_until (float, optional): End year for recording.
        aggregate_sex (bool, optional): Whether to aggregate sexes.
        aggregate_time (str, optional): Time aggregation method.
        scaling (float, optional): Scaling factor for counts.
        resampling_period (float, optional): Resampling period.
        name (str, optional): Name of the monitor.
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
        **kwargs
    ):
        super().__init__(**kwargs)
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins if age_bins is not None else np.arange(0, 100, 5))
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
        # Attributes to be set later
        self.monitor_step = None  # Number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = None  # Number of age groups to record
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)

    def init_pre(self, sim):
        """Initialize the monitor before the simulation starts."""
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
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Generate the year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        self.nags = len(self.age_bins) - 1

        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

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
            self.to_record = {state: {"path": ("diseases", "typhoid")} for state in states_of_interest}
            alive_dict = {"alive": {"path": ("people",)}}
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname} because 'path' is missing in the `to_record` configuration dictionary."
                )
            res_dtype = specs.get("dtype", float)
            attrlbl = (
                attrname.replace("ti", "new") if attrname.startswith("ti") else f"n_{attrname}"
            )
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            sexes = ["b"] if self.aggregate_sex else ["f", "m"]
            for sex in sexes:
                stock_key = f"{sex}_{attrlbl}"
                self.stocks += [
                    ss.Result(
                        self.name,
                        stock_key,
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    ),
                ]
                self.results += [
                    ss.Result(
                        self.name,
                        stock_key,
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    ),
                ]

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

        self.configure_recording_functions()

    def configure_recording_functions(self):
        """Configure recording functions based on sex aggregation."""
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes

    def set_observation_interval(self, sim):
        """
        Set the observation interval based on `record_from` and `record_until`.

        Args:
            sim (Simulation): The simulation instance.
        """
        start_year = self.record_from if (self.record_from is not None and self.record_from >= sim.pars.start) else sim.pars.start
        stop_year = self.record_until if (self.record_until is not None and self.record_until <= sim.pars.end) else sim.pars.end
        self.record_from = start_year
        self.record_until = stop_year

    def _record_fm(self, f_vals, m_vals, stock_name):
        """Record female and male values separately."""
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals

    def _record_b(self, b_vals, stock_name):
        """Record aggregated (both sexes) values."""
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals

    def _apply_individual_sexes(self, sim):
        """Apply recording for individual sexes."""
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_females = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids
            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)

    def _apply_aggregated_sexes(self, sim):
        """Apply recording with aggregated sexes."""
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

    def _default_sampling(self, sim):
        """Default sampling method."""
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1

    def _aggregate_sampling(self, sim):
        """Aggregate sampling method."""
        self._apply(sim)
        self.ti += 1

    def aggregate(self, vals):
        """
        Aggregate the recorded values based on the aggregation function.

        Args:
            vals (np.ndarray): Recorded values.

        Returns:
            np.ndarray: Aggregated values.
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
        Apply the monitor at each timestep if within the observation interval.

        Args:
            sim (Simulation): The simulation instance.
        """
        if self.record_from <= sim.year <= self.record_until:
            self.sample(sim)

    def finalize_results(self):
        """Finalize the results after the simulation ends."""
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()

    def to_df(self):
        """
        Transform results to a pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing the recorded data.
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "count": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0).reset_index(drop=True)
        return df

    def plot(
        self, key=None, t_index=None, fig=None, style="fancy", fig_kw=None, plot_kw=None
    ):
        """
        Plot all results in the simulation after it has run.

        Args:
            key (str, optional): Specific results key to plot. Defaults to all.
            t_index (int or list, optional): Time indices from the year vector to plot.
            fig (Figure, optional): Existing figure to plot into.
            style (str, optional): Matplotlib style to use.
            fig_kw (dict, optional): Keyword arguments for figure creation.
            plot_kw (dict, optional): Keyword arguments for plotting.
        
        Returns:
            Figure: The generated matplotlib figure.
        """
        flat = self.results.flatten()
        flat.pop("yearvec")
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"linewidth": 2}, plot_kw or {})

        yearvec = self.yearvec

        if t_index is None:
            t_index = np.random.choice(len(yearvec) - 2, 5, replace=False)

        with sc.options.with_style(style):
            if key:
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"}

            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                axs = axs.flatten() if isinstance(axs, np.ndarray) else [axs]
            else:
                axs = fig.axes if hasattr(fig, "axes") else [fig]

            for ax, (res_name, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        np.arange(self.nags),
                        res[tidx, :],
                        **plot_kw,
                        label=f"t={yearvec[tidx]:.2f}",
                        alpha=0.6,
                    )
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_title(getattr(res, "label", res_name))
                ax.set_xlabel("Age (years)")
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(
        self, key=None, max_timepoints=16, fig=None, style="fancy", fig_kw=None, plot_kw=None
    ):
        """
        Plot a waterfall plot showing the distribution evolution of a given metric with respect to age.

        Args:
            key (str, optional): Specific results key to plot. Defaults to all.
            max_timepoints (int, optional): Maximum number of timepoints to plot. Defaults to 16.
            fig (Figure, optional): Existing figure to plot into.
            style (str, optional): Matplotlib style to use.
            fig_kw (dict, optional): Keyword arguments for figure creation.
            plot_kw (dict, optional): Keyword arguments for plotting.
        
        Returns:
            Figure: The generated matplotlib figure.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec")

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"linewidth": 2, "y_scaling": 0.9}, plot_kw or {})

        ntpts = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw.pop("y_scaling", 0.9)

        with sc.options.with_style(style):
            if key:
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"}

            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                axs = axs.flatten() if isinstance(axs, np.ndarray) else [axs]
            else:
                axs = fig.axes if hasattr(fig, "axes") else [fig]

            for ax, (res_name, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    if data_ti.sum() == 0:
                        continue  # Skip if no data
                    try:
                        resamples = np.random.choice(
                            self.age_bin_centers,
                            size=self.nags * 100,
                            p=data_ti / data_ti.sum(),
                        )
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_normalized = data_ti / data_ti.max()
                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling * idx,
                            kde_data,
                            color="#2f72de",
                            alpha=0.3,
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_normalized,
                            bottom=y_scaling * idx,
                            color="#2f72de",
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(
                            self.age_bin_centers,
                            kde_data,
                            color="black",
                            alpha=0.7,
                        )
                    except Exception:
                        # Handle cases with insufficient data
                        ax.text(
                            0.5,
                            0.5,
                            "No Data",
                            horizontalalignment="center",
                            verticalalignment="center",
                            transform=ax.transAxes,
                        )

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[ti]:.2f}" for ti in t_indices])
                ax.set_ylabel("Year")
                ax.set_title(getattr(res, "label", res_name))

        sc.figlayout(fig=fig)
        return fig


class StatesConsistencyMonitor(Monitor):
    """Analyzer to check the consistency of state assignments."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True

    def update_results(self, sim):
        """Update results by applying consistency checks."""
        return self.apply(sim)

    def apply(self, sim):
        """
        Check states that should be mutually exclusive and collectively exhaustive.

        Args:
            sim (Simulation): The simulation instance.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError(
                "Individual Boolean States should be mutually exclusive but are not."
            )

        if not mut_exc_2:
            raise ValueError(
                "States Symptomatic and Asymptomatic should be mutually exclusive but are not."
            )

        if not mut_exc_3:
            raise ValueError(
                "States Susceptible and Infected should be mutually exclusive but are not."
            )

        if not mut_exc_4:
            raise ValueError(
                "States Unexposed and Infected should be mutually exclusive but are not."
            )

        # Collectively exhaustive
        coll_exh = (
            typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
            typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError(
                "Individual Boolean States should be collectively exhaustive but are not."
            )

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False

    def plot(self):
        """
        Plotting is not applicable for consistency monitor.
        """
        raise NotImplementedError("StatesConsistencyMonitor does not support plotting.")

    def to_df(self):
        """Convert consistency check result to DataFrame."""
        return pd.DataFrame({"success": [self.success]})
