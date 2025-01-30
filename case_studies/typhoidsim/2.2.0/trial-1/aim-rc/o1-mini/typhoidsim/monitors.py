
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers because they need
to be executed in a specific part of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take as input empirical data and
perform additional calculations, serving as "components" or "steps" in
an optimization process.
"""
import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

from starsim.results import Result, Results


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


def generate_age_bin_labels(age_bins):
    """Generate human-readable labels for age bins."""
    labels = []
    for i in range(len(age_bins) - 1):
        if age_bins[i+1] is None:
            labels.append(f"{age_bins[i]}+")
        else:
            labels.append(f"{age_bins[i]}-{age_bins[i+1]}")
    return labels


def get_attr_vals(sim, path, attrname):
    """
    Retrieve attribute values from the simulation based on a path.

    Args:
        sim (Sim): The simulation object.
        path (tuple): A tuple representing the path to the attribute.
        attrname (str): The name of the attribute.

    Returns:
        np.ndarray: The values of the specified attribute.
    """
    obj = sim
    for p in path:
        obj = getattr(obj, p, None)
        if obj is None:
            raise AttributeError(f"Path {path} is invalid for the simulation object.")
    vals = getattr(obj, attrname, None)
    if vals is None:
        raise AttributeError(f"Attribute {attrname} not found in path {path}.")
    return vals.values


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float, optional): The period at which the monitor records data.
        **kwargs: Additional keyword arguments passed to the Analyzer.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("Plot method must be implemented by the subclass.")

    def to_df(self):
        raise NotImplementedError("to_df method must be implemented by the subclass.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases to account for imperfect sampling/testing
    in the real world.

    For example, in simulations with EMOD for Pakistan, a scaling factor of
    0.6 * 0.75 * reporting_rate is used to account for 60% blood culture
    sensitivity and 75% healthcare seeking. By default, scaling=1.0,
    assuming perfect sampling of the entire population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False,
                 aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels or generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + np.array([b if b is not None else self.age_bins[-2] + 10 for b in self.age_bins[1:]])) / 2.0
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
        self.monitor_step = None  # Number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = len(self.age_bins) - 1  # Number of age groups to record
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = Results(module=self.name)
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
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt
            self.agg_func = None

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        if self.to_record is None:
            # Define default states to record
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: {"path": ("diseases", "typhoid")} for state in states_of_interest}
            # Include 'alive' state from people
            self.to_record["alive"] = {"path": ("people", "alive")}

        # Prepare mappings and result containers
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname}: 'path' is missing in `to_record` configuration.")

            # Determine the result dtype
            res_dtype = float
            if "dtype" in specs:
                res_dtype = specs["dtype"]

            # Customize labels
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti_", "new_")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # Define sexes for aggregation
            sexes = ["b"] if self.aggregate_sex else ["f", "m"]
            for sex in sexes:
                stock_key = f"{sex}_{attrlbl}"
                stock_label = f"{sex}_{reslbl}"
                # Initialize stock results (fixed, not scaled)
                self.stocks += [Result(name=stock_key, label=stock_label,
                                       shape=(self.stock_ntpts, self.nags), dtype=res_dtype,
                                       scale=False),]
                # Initialize main results (scaled)
                self.results += [Result(name=stock_key, label=stock_label,
                                        shape=(self.ntpts, self.nags), dtype=res_dtype,
                                        scale=True),]

        # Add the year vector to results
        self.results += [Result(name="yearvec", label="Calendar years (float representation)",
                                shape=(self.ntpts,), dtype=float, scale=False)]

        # Set up recording functions based on sex aggregation
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        # Select recording functions based on sex aggregation
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """Set the observation period for the monitor based on simulation parameters."""
        if self.record_from is None and self.record_until is None:
            start_year = sim.t.now('year')
            stop_year = sim.t.stop('year')
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, sim.t.now('year'))
            stop_year = sim.t.stop('year')
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.t.now('year')
            stop_year = min(self.record_until, sim.t.stop('year'))
        else:
            start_year = self.record_from
            stop_year = self.record_until
        # Update observation interval
        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """Record female and male values separately."""
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """Record aggregated (both sexes) values."""
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """Apply data recording for individual sexes."""
        ti = self.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_females = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                # New events
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # Current states
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            # Histogram counts by age
            f_vals, _ = np.histogram(sim.people.age[f_uids], bins=self.age_bins)
            m_vals, _ = np.histogram(sim.people.age[m_uids], bins=self.age_bins)

            # Apply scaling
            f_vals = self.scaling * f_vals
            m_vals = self.scaling * m_vals

            # Record the data
            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """Apply data recording for aggregated sexes."""
        ti = self.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                # New events
                b_uids = ((vals == ti) & living_folks).uids
            else:
                # Current states
                b_uids = (vals & living_folks).uids

            # Histogram counts by age
            b_vals, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)

            # Apply scaling
            b_vals = self.scaling * b_vals

            # Record the data
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """Default sampling method for subsampling without aggregation."""
        if self.monitor_step and (sim.ti % self.monitor_step == 0):
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """Sampling method that aggregates data over multiple timesteps."""
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """Aggregate values based on the chosen aggregation function."""
        if self.agg_func is None:
            return vals
        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def apply(self, sim):
        """Apply the sampling method if within the observation interval."""
        current_year = sim.t.now('year')
        if self.record_from <= current_year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """Finalize and aggregate results."""
        for stock_name in self.stocks:
            if self.agg_func:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """Transform results to a pandas DataFrame."""
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1] if self.age_bins[ab_idx + 1] is not None else self.age_bins[ab_idx] + 10,
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None, scatter_kw=None):
        """
        Plot all results in the monitor after the simulation has run.

        Args:
            key (str, optional): The results key to plot (defaults to all).
            t_index (int, optional): Specific time index in the monitor's year vector to plot.
            fig (Figure, optional): Existing figure to plot results into.
            style (str, optional): Plotting style (default "fancy"; options include "simple", None, or any Matplotlib style).
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.
            scatter_kw (dict, optional): Additional keyword arguments for scatter plots (e.g., for data points).

        Returns:
            Matplotlib Figure: The figure object containing the plots.
        """
        self.check_sim_run()

        flat = self.results.flatten()
        flat.pop('yearvec')  # Exclude the year vector from plotting

        if not self.aggregate_sex:
            sexes = ['f', 'm']
        else:
            sexes = ['b']

        n_plots = len(flat) if key is None else len([k for k in flat if k.startswith(key)])
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        n_rows = int(np.ceil(n_plots / n_cols))

        default_figsize = (12, 8)
        fig_kw = sc.mergedicts({'figsize': default_figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)
        scatter_kw = sc.mergedicts({'alpha': 0.3, 'color': 'k'}, scatter_kw)

        if fig is None:
            fig, axs = plt.subplots(n_rows, n_cols, figsize=fig_kw['figsize'], squeeze=False)
        else:
            axs = fig.axes

        axs = axs.flatten()
        plot_idx = 0

        for res_name, res in flat.items():
            if key and not res_name.startswith(key):
                continue

            for sex in sexes:
                stock_name = f"{sex}_{res_name}"
                if stock_name not in self.results:
                    continue
                ax = axs[plot_idx]
                data = self.results[stock_name].values
                years = self.results["yearvec"].values

                # Plot the data
                ax.plot(years, data, label=stock_name, **plot_kw)

                # Customize the plot
                ax.set_title(stock_name)
                ax.set_xlabel('Year')
                ax.set_ylabel('Count')
                ax.legend()
                ax.grid(True)

                plot_idx += 1
                if plot_idx >= len(axs):
                    break
            if plot_idx >= len(axs):
                break

        # Remove unused subplots
        for i in range(plot_idx, len(axs)):
            fig.delaxes(axs[i])

        plt.tight_layout()
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16,  fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.

        Args:
            key (str, optional): The results key to plot (defaults to all).
            max_timepoints (int, optional): Maximum number of timepoints to plot (default 16).
            fig (Figure, optional): Existing figure to plot results into.
            style (str, optional): Plotting style (default "fancy"; options include "simple", None, or any Matplotlib style).
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.

        Returns:
            Matplotlib Figure: The figure object containing the waterfall plots.
        """
        from scipy.stats import gaussian_kde

        self.check_sim_run()

        flat = self.results.flatten()
        flat.pop('yearvec')  # Exclude the year vector from plotting

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        n_plots = len(flat)
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        n_rows = int(np.ceil(n_plots / n_cols)))

        default_figsize = (12, 8)
        fig_kw = sc.mergedicts({'figsize': default_figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        if fig is None:
            fig, axs = plt.subplots(n_rows, n_cols, figsize=fig_kw['figsize'], squeeze=False)
        else:
            axs = fig.axes

        axs = axs.flatten()
        plot_idx = 0

        ntpts = min(max_timepoints, self.ntpts)
        t_indices = np.linspace(0, self.stock_ntpts - 1, ntpts, dtype=int)

        for res_name, res in flat.items():
            for sex in ['f', 'm'] if not self.aggregate_sex else ['b']:
                stock_name = f"{sex}_{res_name}"
                if stock_name not in self.results:
                    continue
                ax = axs[plot_idx]
                data = self.results[stock_name].values
                years = self.yearvec

                for ti in t_indices:
                    try:
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100,
                                                    p=data[ti, :] / data[ti, :].sum())
                        kde = gaussian_kde(resamples)
                        kde_vals = kde(self.age_bin_centers)
                        kde_vals = kde_vals / kde_vals.max() + plot_kw.get('y_scaling', 0.9) * ti
                        normalized_data = data[ti, :] / data[ti, :].max()

                        ax.fill_between(self.age_bin_centers, plot_kw.get('y_scaling', 0.9) * ti, kde_vals, color='#2f72de', alpha=0.3)
                        ax.bar(self.age_bin_centers, normalized_data, bottom=plot_kw.get('y_scaling', 0.9) * ti, color='#2f72de', alpha=0.3, edgecolor="white")
                        ax.plot(self.age_bin_centers, kde_vals, color='black', alpha=0.7)
                    except Exception as e:
                        if self.aggregate_sex:
                            ax.text(0.5, 0.5, f"No data for {stock_name}", transform=ax.transAxes,
                                    horizontalalignment='center', verticalalignment='center')
                        else:
                            ax.text(0.5, 0.5, f"No data for {stock_name}", transform=ax.transAxes,
                                    horizontalalignment='center', verticalalignment='center')

                # Customize the plot
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(plot_kw.get('y_scaling', 0.9) * np.arange(len(t_indices)))
                ax.set_yticklabels(years[t_indices])
                ax.set_ylabel('Year')
                ax.set_title(stock_name)
                ax.grid(True)

                plot_idx += 1
                if plot_idx >= len(axs):
                    break
            if plot_idx >= len(axs):
                break

        # Remove unused subplots
        for i in range(plot_idx, len(axs)):
            fig.delaxes(axs[i])

        plt.tight_layout()
        return fig


class states_consistency_monitor(Monitor):
    """Analyzer to ensure consistency of state definitions across the simulation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        """Check states consistency and update results."""
        self.apply(sim)
        return

    def apply(self, sim):
        """
        Checks that states are mutually exclusive and collectively exhaustive.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        # Update success status
        self.success = mut_exc_1 and mut_exc_2 and mut_exc_3 and mut_exc_4 and coll_exh
        return


