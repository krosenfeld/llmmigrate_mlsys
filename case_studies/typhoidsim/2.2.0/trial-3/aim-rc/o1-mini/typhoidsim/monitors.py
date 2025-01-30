
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers to ensure they are executed
in the appropriate part of the simulation workflow.

This module emphasizes a functional distinction between classes that
only subsample and/or aggregate simulated data (monitors), and classes
that can optionally take empirical data as input, perform additional calculations,
and be used as "components" or "steps" in an optimization process.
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
        period (float, optional): The period at which to perform measurements (default: None, meaning every timestep).
        **kwargs: Additional keyword arguments passed to ss.Analyzer.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def step_state(self):
        """
        Override the step_state method if needed.
        By default, passive monitors do not alter the state of the simulation.
        """
        pass

    def plot(self):
        raise NotImplementedError("Plot method must be implemented by subclasses.")

    def to_df(self):
        raise NotImplementedError("to_df method must be implemented by subclasses.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases to account for imperfect sampling/testing
    in the real-world.

    Example:
        scaling=0.6 * 0.75 corresponds to 60% blood culture sensitivity and
        75% health care seeking.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False,
                 aggregate_time=None, scaling=1.0, resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 101, 10)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{i}-{i+9}" for i in self.age_bins[:-1]]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0

        # Attributes that will be set later
        self.monitor_step = None  # Number of timesteps per resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = len(self.age_bins) - 1  # Number of age groups
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(module=self.name)  # Internal storage for results

        # Initialize by calling init_pre
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)
        self.configure_aggregation()
        self.initialize_to_record()
        self.configure_recording_functions()
        self.initialize_results()
        return

    def configure_aggregation(self):
        """
        Configure aggregation functions based on the aggregate_time parameter.
        """
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None  # Placeholder for custom subsampling
        }

        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / self.sim.t.dt) if self.monitor_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else self.sim.t.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = self.sim.t.dt
            self.agg_func = None
        return

    def initialize_to_record(self):
        """
        Initialize the to_record dictionary with default states if not provided.
        """
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
                "alive"
            ]
            self.to_record = {state: {"path": ("diseases", "typhoid")} for state in states_of_interest}
        return

    def initialize_results(self):
        """
        Initialize the Results object with appropriate fields.
        """
        # Mapping from attribute names to stock names
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} without a 'path' in to_record configuration.")

            res_dtype = specs.get("dtype", float)
            attrlbl = attrname.replace("ti_", "new_") if attrname.startswith("ti_") else f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)

            self.attrname_to_stockname[attrname] = attrlbl

            sexes = ["b"] if self.aggregate_sex else ["f", "m"]
            for sex in sexes:
                stock_name = f"{sex}_{attrlbl}"
                self.stocks += [
                    ss.Result(self.name, stock_name, (self.stock_ntpts, self.nags),
                              dtype=res_dtype, scale=False, label=f"{sex}_{reslbl}")
                ]
                self.results += [
                    ss.Result(self.name, stock_name, (self.ntpts, self.nags),
                              dtype=res_dtype, scale=True, label=f"{sex}_{reslbl}")
                ]

        # Add yearvec to results
        self.results += [
            ss.Result(self.name, "yearvec", (self.ntpts,),
                      dtype=float, scale=False, label="Calendar years (float representation)")
        ]
        return

    def configure_recording_functions(self):
        """
        Configure recording functions based on whether sex aggregation is enabled.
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
        Set the observation interval based on record_from and record_until parameters.
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.end
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, sim.pars.start)
            stop_year = sim.pars.end
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = min(self.record_until, sim.pars.end)
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        self.yearvec = sc.inclusiverange(start_year, stop_year, self.monitor_period)
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values separately.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated values for both sexes.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Apply recording for individual sexes.
        """
        ti = self.ti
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

            # Histogram counts
            f_counts, _ = np.histogram(sim.people.age[f_uids], bins=self.age_bins)
            m_counts, _ = np.histogram(sim.people.age[m_uids], bins=self.age_bins)

            # Apply scaling
            f_vals = self.scaling * f_counts
            m_vals = self.scaling * m_counts

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Apply recording for aggregated sexes.
        """
        ti = self.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            # Histogram counts
            b_counts, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)

            # Apply scaling
            b_vals = self.scaling * b_counts

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """
        Perform default sampling at each monitor_step.
        """
        if self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Perform aggregated sampling, useful for specific aggregation strategies.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Aggregate the stored values based on the aggregation function.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)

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
        Apply the monitoring based on the current simulation year.

        Args:
            sim (Sim): The simulation object.
        """
        if self.record_from <= sim.t.now('year') <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Finalize all recorded results by aggregating and storing them.
        """
        for stock_name in self.stocks:
            if self.agg_func:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name].values)
            else:
                self.results[stock_name][:] = self.stocks[stock_name].values

        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return

    def to_df(self):
        """
        Convert the recorded histograms to a Pandas DataFrame.

        Returns:
            pd.DataFrame: A dataframe containing all recorded histograms.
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
                    "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all recorded histograms.

        Args:
            key (str, optional): Specific result keys to plot. If None, plot all.
            t_index (int, optional): Specific time indices to highlight or label.
            fig (matplotlib.figure.Figure, optional): Existing figure to plot on.
            style (str, optional): Matplotlib style to use.
            fig_kw (dict, optional): Additional keyword arguments for figure creation.
            plot_kw (dict, optional): Additional keyword arguments for plotting.
        """
        self.check_results_ready('Please run the sim before plotting')

        # Prepare inputs
        flat = self.results.flatten()
        flat.pop('yearvec')

        # Determine layout
        n_plots = len(flat)
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        n_rows = int(np.ceil(n_plots / n_cols))
        default_figsize = (8 * n_cols, 6 * n_rows)
        fig_kw = sc.mergedicts({"figsize": default_figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"lw": 2}, plot_kw or {})

        # Create figure
        if fig is None:
            fig, axs = plt.subplots(n_rows, n_cols, figsize=fig_kw["figsize"])
            axs = axs.flatten() if n_plots > 1 else [axs]
        else:
            axs = fig.axes

        with sc.options.with_style(style):
            for ax, (key, res) in zip(axs, flat.items()):
                ax.bar(self.age_bin_centers, res.values, width=np.diff(self.age_bins), align='center', **plot_kw)
                ax.set_title(res.full_label)
                ax.set_xlabel('Age (years)')
                ax.set_ylabel('Count')
                ax.set_xticks(self.age_bin_centers)
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.grid(True)

        # Adjust layout and show
        plt.tight_layout()
        return ss.return_fig(fig)

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.

        Args:
            key (str, optional): Specific result keys to plot. If None, plot all.
            max_timepoints (int, optional): Maximum number of timepoints to plot (default: 16).
            fig (matplotlib.figure.Figure, optional): Existing figure to plot on.
            style (str, optional): Matplotlib style to use.
            fig_kw (dict, optional): Additional keyword arguments for figure creation.
            plot_kw (dict, optional): Additional keyword arguments for plotting.

        Returns:
            matplotlib.figure.Figure: The plotted figure.
        """
        from scipy.stats import gaussian_kde

        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        n_rows = 1  # Single row for waterfall plots
        default_figsize = (8 * n_cols, 6 * n_rows)
        fig_kw = sc.mergedicts({"figsize": default_figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw or {})

        # Select time indices
        ntpts = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, ntpts-1, ntpts, dtype=int)

        # Time vector
        yearvec = self.yearvec
        y_scaling = plot_kw.pop("y_scaling", 0.9)

        # Create figure
        if fig is None:
            fig, axs = plt.subplots(n_rows, n_cols, figsize=fig_kw["figsize"])
            axs = axs.flatten() if n_cols > 1 else [axs]
        else:
            axs = fig.axes

        with sc.options.with_style(style):
            for ax, (key, res) in zip(axs, flat.items()):
                # Loop through the selected time points and create kernel density estimates
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    try:
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100,
                                                     p=data_ti / data_ti.sum())
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = (kde_data / kde_data.max()) + (y_scaling * idx)
                        data_ti_scaled = (data_ti / data_ti.max())

                        ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, color='#2f72de', alpha=0.3)
                        ax.bar(self.age_bin_centers, data_ti_scaled, bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white")
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except Exception as e:
                        ss.warn(f"Could not plot time index {ti}: {e}")
                        pass

                # Labels and annotations
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_ylabel('Year')
                ax.set_yticks([y_scaling * i for i in range(len(t_indices))])
                ax.set_yticklabels([yearvec[ti] for ti in t_indices])
                ax.set_title(res.full_label)
                ax.grid(True)

        plt.tight_layout()
        return ss.return_fig(fig)


class states_consistency_monitor(Monitor):
    """
    Analyzer to ensure consistency of state transitions within the simulation.
    
    Specifically, it checks that mutually exclusive and collectively exhaustive states are maintained.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(period=period, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step_state(self):
        """
        Perform consistency checks at each simulation timestep.
        """
        super().step_state()
        self.check_consistency()
        return

    def check_consistency(self):
        """
        Check that states are mutually exclusive and collectively exhaustive.
        """
        typ = self.sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent &
                     typ.acute & typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('Boolean states are not mutually exclusive as expected.')

        if not mut_exc_2:
            raise ValueError('Symptomatic and Asymptomatic states are not mutually exclusive.')

        if not mut_exc_3:
            raise ValueError('Susceptible and Infected states are not mutually exclusive.')

        if not mut_exc_4:
            raise ValueError('Unexposed and Infected states are not mutually exclusive.')

        # Collectively exhaustive states
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent |
                    typ.acute | typ.subclinical | typ.chronic |
                    typ.recovered | self.sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Boolean states are not collectively exhaustive.')

        self.success = all([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        return

    def finalize(self):
        """
        Finalize the monitor by summarizing the consistency results.
        """
        if not self.success:
            print(f"{self.name}: Inconsistencies detected in state transitions.")
        else:
            print(f"{self.name}: All state transitions are consistent.")
        super().finalize()
        return

    def plot(self):
        """
        Plot the consistency monitor results.
        Currently not implemented as it's a simple pass/fail check.
        """
        mic = "Success" if self.success else "Failure"
        print(f"{self.name} Plot: {mic}")
        return

    def to_df(self):
        """
        Export consistency results to a DataFrame.
        """
        data = {
            "Consistency Check": ["Mutually Exclusive 1", "Mutually Exclusive 2",
                                   "Mutually Exclusive 3", "Mutually Exclusive 4",
                                   "Collectively Exhaustive"],
            "Pass": [self.success]
        }
        df = pd.DataFrame(data)
        return df
