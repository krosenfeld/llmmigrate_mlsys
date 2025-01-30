
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers because they need
to be executed in a specific part of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take empirical data as input and
perform additional calculations, acting as "components" or "steps" in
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
        period (float, optional): The observation period. Defaults to None.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period

    def initialize(self, sim):
        """
        Initialize the monitor before the simulation starts.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        super().initialize(sim)

    def plot(self):
        """
        Plot the monitoring results.

        Raises:
            NotImplementedError: If not implemented in the subclass.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Convert the monitoring results to a pandas DataFrame.

        Raises:
            NotImplementedError: If not implemented in the subclass.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases for imperfect sampling/testing
    in the real world.

    For instance, in the Pakistan simulations with EMOD, a value of 0.6 * 0.75 *
    reporting_rate (EMOD parameter) is used to account for 60% blood culture sensitivity
    and 75% health care seeking. By default, scaling=1.0 assumes
    perfect sampling of the entire population.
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
        # Attributes set during initialization
        self.monitor_step = None  # Number of "dt" intervals per resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = None  # Number of age groups to record
        self.yearvec = None  # Year vector for this monitor
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)

    def initialize(self, sim):
        """
        Initialize the monitor before the simulation starts.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        super().initialize(sim)
        self.set_observation_interval(sim)
        self.configure_aggregation(sim)
        self.setup_age_bins()
        self.setup_records()
        self.configure_recording_functions()

    def configure_aggregation(self, sim):
        """
        Configure aggregation parameters based on the simulation settings.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None,
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(
            self.record_from, self.record_until, self.monitor_period
        )

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.dt)
            )

    def setup_age_bins(self):
        """
        Setup age bin labels and centers.
        """
        self.nags = len(self.age_bins) - 1  # Number of age groups

        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        # Mapping from age bin label to index
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

    def setup_records(self):
        """
        Setup the records to monitor based on the states of interest.
        """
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
            self.to_record = {
                state: dict(path=("diseases", "typhoid")) for state in states_of_interest
            }
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname} because 'path' is missing in the `to_record` configuration."
                )

            res_dtype = specs["dtype"] if "dtype" in specs else float
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            sexes = ["b"] if self.aggregate_sex else ["f", "m"]
            for sex in sexes:
                stock_name = f"{sex}_{attrlbl}"
                self.stocks += [
                    ss.Result(
                        self.name,
                        stock_name,
                        (self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    ),
                ]

                self.results += [
                    ss.Result(
                        self.name,
                        stock_name,
                        (self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    ),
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

    def configure_recording_functions(self):
        """
        Configure the recording functions based on whether sexes are aggregated.
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes

    def set_observation_interval(self, sim):
        """
        Set the observation period for the monitor.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        start_year = self.record_from if self.record_from is not None else sim.pars.start
        stop_year = self.record_until if self.record_until is not None else sim.pars.end

        start_year = max(start_year, sim.pars.start)
        stop_year = min(stop_year, sim.pars.end)

        self.record_from = start_year
        self.record_until = stop_year

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values.

        Args:
            f_vals (np.ndarray): Female values.
            m_vals (np.ndarray): Male values.
            stock_name (str): The stock name to record.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values.

        Args:
            b_vals (np.ndarray): Aggregated values.
            stock_name (str): The stock name to record.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals

    def _apply_individual_sexes(self, sim):
        """
        Apply recording for individual sexes.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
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

            f_vals = self.scaling * np.histogram(
                sim.people.age[f_uids], bins=self.age_bins
            )[0]
            m_vals = self.scaling * np.histogram(
                sim.people.age[m_uids], bins=self.age_bins
            )[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)

    def _apply_aggregated_sexes(self, sim):
        """
        Apply recording for aggregated sexes.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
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
        """
        Default sampling method based on the monitoring step.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1

    def _aggregate_sampling(self, sim):
        """
        Aggregated sampling method that collects all data before aggregating.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        self._apply(sim)
        self.ti += 1

    def aggregate(self, vals):
        """
        Aggregate the recorded values based on the aggregation function.

        Args:
            vals (np.ndarray): The values to aggregate.

        Returns:
            np.ndarray: The aggregated values.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(
            -1, self.monitor_step, self.nags
        )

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
        Apply the monitor at each timestep.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        if self.record_from <= sim.year <= self.record_until:
            self.sample(sim)

    def finalize(self):
        """
        Finalize the results after the simulation ends.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize()

    def to_df(self):
        """ 
        Transform results to a pandas DataFrame. 
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                    "age_bin_ub": self.age_bins[ab_idx + 1],  # Upper bound
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0).reset_index(drop=True)
        return df

    def plot(
        self,
        key=None,
        t_index=None,
        fig=None,
        style="fancy",
        fig_kw=None,
        plot_kw=None,
    ):
        """
        Plot all results in the Sim object after the simulation has run.

        Args:
            key (str, optional): The results key to plot (default is all).
            t_index (int or list, optional): The time indices to plot.
            fig (matplotlib.figure.Figure, optional): Existing figure to plot on.
            style (str, optional): Plotting style (default "fancy").
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.

        Returns:
            matplotlib.figure.Figure: The resulting figure.
        """
        flat = self.results.flatten()
        flat.pop("yearvec")
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"lw": 2}, plot_kw or {})

        yearvec = self.yearvec

        if t_index is None:
            t_index = np.random.choice(len(yearvec) - 2, 5, replace=False)

        with sc.options.with_style(style):
            if key is not None:
                flat = {
                    k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"
                }

            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (key, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(
                        np.arange(len(self.age_bin_centers)),
                        res[tidx, :],
                        **plot_kw,
                        label=f"t={yearvec[tidx]:.2f}",
                        alpha=0.6,
                    )
                ax.set_xticks(np.arange(len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                title = getattr(res, "label", key)
                ax.set_title(title)
                ax.set_xlabel("Age (years)")
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(
        self,
        key=None,
        max_timepoints=16,
        fig=None,
        style="fancy",
        fig_kw=None,
        plot_kw=None,
    ):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.

        Args:
            key (str, optional): The results key to plot (default is all).
            max_timepoints (int, optional): Max number of timepoints to plot (default 16).
            fig (matplotlib.figure.Figure, optional): Existing figure to plot on.
            style (str, optional): Plotting style (default "fancy").
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.

        Returns:
            matplotlib.figure.Figure: The resulting figure.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec")

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw or {})

        ntpts = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw.get("y_scaling", 0.9)

        with sc.options.with_style(style):
            if key is not None:
                flat = {
                    k: v
                    for k, v in flat.items()
                    if k.startswith(key) and k.name != "yearvec"
                }

            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (key, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    if np.sum(data_ti) == 0:
                        continue
                    try:
                        resamples = np.random.choice(
                            self.age_bin_centers,
                            size=self.nags * 100,
                            p=data_ti / data_ti.sum(),
                        )
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_ti_normalized = data_ti / data_ti.max()
                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling * idx,
                            kde_data,
                            color="#2f72de",
                            alpha=0.3,
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_ti_normalized,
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
                        # Handle cases with insufficient data for KDE
                        ax.text(
                            0.5,
                            0.5,
                            "No data",
                            horizontalalignment="center",
                            verticalalignment="center",
                            transform=ax.transAxes,
                        )

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([yearvec[ti] for ti in t_indices])
                ax.set_ylabel("Year")
                title = getattr(res, "label", key)
                ax.set_title(title)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """ 
    Analyzer to track state consistency -- use for debugging purposes.
    Ensures that states are mutually exclusive and collectively exhaustive.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True

    def update_results(self, sim):
        """
        Update the results by applying the consistency checks.

        Args:
            sim (starsim.Simulation): The simulation instance.
        """
        self.apply(sim)

    def apply(self, sim):
        """
        Apply consistency checks to ensure states are mutually exclusive and collectively exhaustive.

        Args:
            sim (starsim.Simulation): The simulation instance.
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
                "Individual Boolean States should be collectively exhaustive but are not."
            )

        # Final consistency check
        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        self.success = checkall.all()
