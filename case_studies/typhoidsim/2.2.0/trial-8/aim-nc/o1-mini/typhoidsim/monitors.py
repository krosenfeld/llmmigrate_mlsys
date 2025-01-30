
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers to ensure they are
executed in a specific part of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors) and
classes that can optionally take empirical data as input, perform
additional calculations, and be used as "components" or "steps" in
an optimization process.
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

    Args:
        period (float, optional): Observation period for the monitor.
        **kwargs: Additional keyword arguments passed to the base Analyzer.
    """

    def __init__(self, period: float = None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.next_obs_time = 0.0
        return

    def init(self, sim: ss.Simulation):
        """
        Initialization before the simulation starts.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        super().init(sim)
        self.init_pre(sim)
        return

    def init_pre(self, sim: ss.Simulation):
        """
        Pre-initialization steps.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(tyd.sorry_msg)

    def to_df(self) -> pd.DataFrame:
        raise NotImplementedError(tyd.sorry_msg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases for imperfect sampling/testing
    in the real world.

    For example, in the Pakistan simulations with EMOD, a value of 0.6 * 0.75 *
    reporting_rate (EMOD parameter) is used to account for 60% blood culture
    sensitivity and 75% healthcare seeking. By default, scaling=1.0,
    assuming perfect sampling of the entire population.
    """

    def __init__(
        self,
        age_bins: list = None,
        age_bin_labels: list = None,
        to_record: dict = None,
        record_from: float = None,
        record_until: float = None,
        aggregate_sex: bool = False,
        aggregate_time: str = None,
        scaling: float = 1.0,
        resampling_period: float = None,
        name: str = None,
        **kwargs
    ):
        super().__init__(period=resampling_period, **kwargs)
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else None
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
        # Attributes that will be set later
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
        return

    def init_pre(self, sim: ss.Simulation):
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

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)  # Number of time points in the final result arrays
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # Time points for internal stock arrays

        self.nags = len(self.age_bins) - 1 if self.age_bins is not None else 0  # Number of age groups

        if self.age_bin_labels is None and self.age_bins is not None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        if self.age_bins is not None:
            # Save a mapping between human-readable age bin label and column index in the results array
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
                    f"Cannot record '{attrname}' because 'path' is missing in the `to_record` configuration dictionary."
                )
            else:
                res_dtype = specs.get("dtype", float)
                if attrname.startswith("ti"):
                    attrlbl = attrname.replace("ti", "new")
                else:
                    attrlbl = f"n_{attrname}"

                reslbl = specs.get("label", attrlbl)
                self.attrname_to_stockname[attrname] = attrlbl

                sexes = ["b"] if self.aggregate_sex else ["f", "m"]
                for sex in sexes:
                    stock_label = f"{sex}_{reslbl}"
                    self.stocks += [
                        ss.Result(
                            self.name,
                            f"{sex}_{attrlbl}",
                            (self.stock_ntpts, self.nags),
                            dtype=res_dtype,
                            scale=False,
                            label=stock_label,
                        )
                    ]

                    self.results += [
                        ss.Result(
                            self.name,
                            f"{sex}_{attrlbl}",
                            (self.ntpts, self.nags),
                            dtype=res_dtype,
                            scale=True,
                            label=stock_label,
                        )
                    ]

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

        # Configure the monitor
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        # Select which function should be used
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim: ss.Simulation):
        """Set the observation period endpoints recorded by this monitor."""
        pars = sim.pars
        if self.record_from is None and self.record_until is None:
            start_year = pars.start
            stop_year = pars.end
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, pars.start)
            stop_year = pars.end
        elif self.record_from is None and self.record_until is not None:
            start_year = pars.start
            stop_year = min(self.record_until, pars.end)
        else:
            start_year = self.record_from
            stop_year = self.record_until
        # Update
        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals: np.ndarray, m_vals: np.ndarray, stock_name: str):
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals: np.ndarray, stock_name: str):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim: ss.Simulation):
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
        return

    def _apply_aggregated_sexes(self, sim: ss.Simulation):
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

    def _default_sampling(self, sim: ss.Simulation):
        if sim.t >= self.next_obs_time:
            self._apply(sim)
            self.ti += 1
            self.next_obs_time += self.monitor_period
        return

    def _aggregate_sampling(self, sim: ss.Simulation):
        # Stores everything, then aggregates at the end
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals: np.ndarray) -> np.ndarray:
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

    def analyze(self, sim: ss.Simulation):
        """
        Analyze the simulation at a given timestep.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize(self, sim: ss.Simulation):
        """
        Finalize results after the simulation ends.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize(sim)
        return

    def to_df(self) -> pd.DataFrame:
        """Transform results to a pandas DataFrame."""
        # TODO: Export year bin information too, which will be useful for calibration
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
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
        df = pd.concat(dfs, axis=0).reset_index(drop=True)
        return df

    def plot(
        self,
        key: str = None,
        t_index: list = None,
        fig: object = None,
        style: str = "fancy",
        fig_kw: dict = None,
        plot_kw: dict = None,
    ) -> object:
        """
        Plot all results in the Sim object after the simulation has run.

        Args:
            key (str, optional): The results key to plot (defaults to all).
            t_index (list, optional): The time indices in the monitor's yearvec vector.
            fig (Figure, optional): Existing figure to plot into.
            style (str, optional): Plotting style (default "fancy"; options include "simple", None, or any Matplotlib style).
            fig_kw (dict, optional): Keyword arguments for `plt.subplots()`.
            plot_kw (dict, optional): Keyword arguments for `plt.plot()`.

        Returns:
            fig (Figure): The Matplotlib figure object.
        """
        import matplotlib.pyplot as plt

        # Default configurations
        fig_kw = sc.mergedicts({"figsize": (10, 8)}, fig_kw)
        plot_kw = sc.mergedicts({"linewidth": 2}, plot_kw)

        # Prepare the data
        flat = self.results.flatten()
        flat.pop("yearvec", None)
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)

        # Time vector
        yearvec = self.yearvec

        if t_index is None:
            t_index = np.random.choice(len(yearvec) - 2, 5, replace=False)

        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k != "yearvec"}

            # Create figure and axes
            if fig is None:
                fig, axs = plt.subplots(
                    nrows=int(np.ceil(len(flat) / n_cols)),
                    ncols=n_cols,
                    figsize=fig_kw.get("figsize", (10, 8)),
                    squeeze=False,
                )
                axs = axs.flatten()
            else:
                axs = fig.axes

            # Plot each result
            for ax, (res_name, res_data) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        np.arange(self.nags),
                        res_data[tidx, :],
                        **plot_kw,
                        label=f"t={yearvec[tidx]:.2f}",
                        alpha=0.5,
                    )
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_title(res_data.label if hasattr(res_data, "label") else res_name)
                ax.set_xlabel("Age (years)")
                ax.set_ylabel("Count")
                ax.legend()

            # Adjust layout
            plt.tight_layout()

        return fig

    def plot_waterfall(
        self,
        key: str = None,
        max_timepoints: int = 16,
        fig: object = None,
        style: str = "fancy",
        fig_kw: dict = None,
        plot_kw: dict = None,
    ) -> object:
        """
        Plot a waterfall showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.

        Args:
            key (str, optional): The results key to plot (defaults to all).
            max_timepoints (int, optional): Maximum number of timepoints to plot (default: 16).
            fig (Figure, optional): Existing figure to plot into.
            style (str, optional): Plotting style (default "fancy"; options include "simple", None, or any Matplotlib style).
            fig_kw (dict, optional): Keyword arguments for `plt.subplots()`.
            plot_kw (dict, optional): Keyword arguments for plotting.

        Returns:
            fig (Figure): The Matplotlib figure object.
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde

        # Default configurations
        fig_kw = sc.mergedicts({"figsize": (12, 8)}, fig_kw)
        plot_kw = sc.mergedicts({"linewidth": 2, "y_scaling": 0.9}, plot_kw)

        # Determine time indices to plot
        ntpts = self.ntpts
        if ntpts < max_timepoints:
            selected_tpts = range(ntpts)
        else:
            selected_tpts = np.linspace(0, ntpts - 1, max_timepoints, dtype=int)

        # Time vector
        yearvec = self.yearvec
        y_scaling = plot_kw.pop("y_scaling")

        # Prepare the data
        flat = self.results.flatten()
        flat.pop("yearvec", None)

        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k != "yearvec"}

            # Create figure and axes
            if fig is None:
                fig, axs = plt.subplots(
                    nrows=1,
                    ncols=len(flat),
                    figsize=fig_kw.get("figsize", (12, 8)),
                    squeeze=False,
                )
                axs = axs.flatten()
            else:
                axs = fig.axes

            # Plot each result
            for ax, (res_name, res_data) in zip(axs, flat.items()):
                for idx, tidx in enumerate(selected_tpts):
                    data_ti = res_data[tidx, :]
                    if data_ti.sum() == 0:
                        continue  # Skip if no data in this timepoint
                    try:
                        resamples = np.random.choice(
                            self.age_bin_centers, size=self.nags * 100, p=data_ti / data_ti.sum()
                        )
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_normalized = data_ti / data_ti.max()
                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling * idx,
                            kde_data,
                            color='#2f72de',
                            alpha=0.3,
                            label=f"t={yearvec[tidx]:.2f}" if idx == 0 else "",
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_normalized,
                            bottom=y_scaling * idx,
                            color='#2f72de',
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except Exception as e:
                        sc.warn(f"Skipping timepoint {tidx} due to error: {e}")
                        continue

                # Labels and annotations
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_ylabel("Year")
                ax.set_yticks(y_scaling * np.arange(len(selected_tpts)))
                ax.set_yticklabels([f"{yearvec[tidx]:.2f}" for tidx in selected_tpts])
                ax.set_title(res_data.label if hasattr(res_data, "label") else res_name)
                ax.legend()

            # Adjust layout
            plt.tight_layout()

        return fig


class states_consistency_monitor(Monitor):
    """Analyzer to track state consistency -- used for debugging purposes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def analyze(self, sim: ss.Simulation):
        """
        Update results by applying state consistency checks.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        self.apply(sim)
        return

    def apply(self, sim: ss.Simulation):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.

        Args:
            sim (ss.Simulation): The simulation instance.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(
            typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
            typ.subclinical & typ.chronic & typ.recovered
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
            raise ValueError("States Immune and Infected should be mutually exclusive but are not.")

        # Collectively exhaustive
        coll_exh = (
            typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
            typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError("Individual Boolean States should be collectively exhaustive but are not.")

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return
