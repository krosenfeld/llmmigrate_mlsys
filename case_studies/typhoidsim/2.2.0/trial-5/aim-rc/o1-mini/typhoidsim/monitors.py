
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Modules and Analyzers to facilitate
execution in specific parts of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors) and
classes that can optionally take empirical data as input to perform
additional calculations, suitable for integration into optimization processes.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

__all__ = ["StatesConsistencyMonitor", "HistogramsByAgeSexMonitor"]


class Monitor(ss.Module):
    """
    Base class for passive measurements / observation processes.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("Plot method not implemented for Monitor.")

    def to_df(self):
        raise NotImplementedError("to_df method not implemented for Monitor.")


class HistogramsByAgeSexMonitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real world.

    For instance, settings can be used to adjust for blood culture sensitivity
    and health care seeking. By default, scaling=1.0, assuming perfect
    sampling of the entire population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.linspace(0, 100, 21)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{int(low)}-{int(high)}" for low, high in zip(self.age_bins[:-1], self.age_bins[1:])]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0

        # Attributes to be set during initialization
        self.monitor_step = None  # Number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = len(self.age_bins) - 1  # Number of age groups to record
        self.yearvec = None  # Monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(module=self.name)
        self.results = ss.Results(module=self.name)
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
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Define the year vector based on observation interval and resampling period
        self.yearvec = np.arange(
            self.record_from if self.record_from is not None else sim.pars.start,
            self.record_until + self.monitor_period if self.record_until is not None else sim.pars.stop,
            self.monitor_period
        )

        # Ensure the probability array matches the year vector length
        if len(self.yearvec) != len(self.prob):
            if len(self.prob) == 1:
                self.prob = np.full(len(self.yearvec), self.prob[0])
            else:
                errormsg = f'Length of years incompatible with length of probabilities: {len(self.yearvec)} vs {len(self.prob)}'
                raise ValueError(errormsg)
        else:
            self.prob = ss.utils.smoothinterp(self.yearvec, self.yearvec, self.prob, smoothness=0)

        # Adjust probability based on the simulation's timestep if it's an annual probability
        if self.annual_prob:
            self.prob = 1 - (1 - self.prob) ** sim.dt

        # Configure recording functions based on aggregation settings
        self.configure_recording_functions()

        # Initialize results structures
        self.initialize_results()
        return

    def configure_recording_functions(self):
        """
        Select and configure the appropriate recording and aggregation functions
        based on whether sex aggregation is required.
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """Set the observation period based on provided start and stop years."""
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
        # Update observation interval
        self.record_from = start_year
        self.record_until = stop_year
        return

    def initialize_results(self):
        """Initialize result structures based on what needs to be recorded."""
        to_record = self.to_record if self.to_record else self.default_to_record()
        self.initialize_results_from_to_record(to_record)
        return

    def default_to_record(self):
        """Define default states to record if none are provided."""
        # Example default states: infected, recovered, dead
        return {
            "infected": {"path": ("diseases", "typhoid")},
            "recovered": {"path": ("diseases", "typhoid")},
            "dead": {"path": ("people", "dead")}
        }

    def initialize_results_from_to_record(self, to_record):
        """
        Initialize Results objects based on the `to_record` configuration.
        Handles both individual sexes and aggregated sexes.
        """
        for attrname, specs in to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record '{attrname}' as 'path' is missing in `to_record` configuration.")

            path = specs["path"]
            res_dtype = float  # Default data type

            # Retrieve the data type from the path
            if isinstance(path, tuple) and len(path) >= 2:
                data_module, data_key = path[:2]
                if hasattr(self.sim, data_module):
                    module = getattr(self.sim, data_module)
                    if hasattr(module, data_key):
                        state = getattr(module, data_key)
                        if isinstance(state, ss.Arr):
                            res_dtype = state.dtype

            reslbl = specs.get("label", f"n_{attrname}")

            # Define sexes for recording
            if self.aggregate_sex:
                sexes = ["b"]   # Aggregate both sexes
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                stock_result = ss.Result(
                    module=self.name,
                    name=f"{sex}_{attrname}",
                    shape=(self.stock_ntpts, self.nags),
                    dtype=res_dtype,
                    scale=False,
                    label=f"{sex}_{reslbl}"
                )
                self.stocks += [stock_result]

                sim_result = ss.Result(
                    module=self.name,
                    name=f"{sex}_{attrname}",
                    shape=(self.ntpts, self.nags),
                    dtype=res_dtype,
                    scale=True,
                    label=f"{sex}_{reslbl}"
                )
                self.results += [sim_result]

        # Add year vector to results
        self.results += [ss.Result(
            module=self.name,
            name="yearvec",
            shape=(len(self.yearvec), ),
            dtype=float,
            scale=False,
            label="Calendar years"
        )]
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
            vals = self.extract_attribute(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids
            f_vals = self.scaling * \
                     np.histogram(sim.people.age.female[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * \
                     np.histogram(sim.people.age.male[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """Apply data recording for aggregated sexes."""
        ti = self.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = self.extract_attribute(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids
            b_vals = self.scaling * \
                     np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def extract_attribute(self, sim, path, attrname):
        """
        Helper method to extract attribute values from the simulation based on the provided path.
        """
        module, key = path[:2]
        if hasattr(sim, module):
            mod = getattr(sim, module)
            if hasattr(mod, key):
                state = getattr(mod, key)
                if isinstance(state, ss.Arr):
                    return state.values
        return np.zeros(sim.people.n_agents, dtype=bool)  # Default empty array if not found

    def _default_sampling(self, sim):
        """Default sampling method based on monitor_step."""
        if self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """Aggregation sampling method."""
        self._apply(sim)
        self.ti += 1
        return

    def finalize_results(self):
        """
        Finalize and aggregate results after the simulation has run.
        """
        for stock_name in self.stocks.keys():
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def aggregate(self, vals):
        """
        Aggregate values based on the specified aggregation function.
        """
        if self.agg_func is None:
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

    def to_df(self):
        """
        Transform recorded results into a pandas DataFrame.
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
        if dfs:
            df = pd.concat(dfs, axis=0)
        else:
            df = pd.DataFrame()
        return df

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.

        Args:
            key (str): the results key to plot (by default, all)
            max_timepoints (int, optional): The maximum number of timepoints to plot, defaults to 16.
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.subplots()``
            plot_kw (dict): passed to ``plt.plot()``

        Returns:
            matplotlib.figure.Figure: The resulting figure
        """
        from scipy.stats import gaussian_kde

        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')

        n_cols = int(np.ceil(np.sqrt(len(flat))))  # Number of columns of axes
        default_figsize = (8, 6)
        figsize = tuple(np.array(default_figsize) * np.clip((n_cols - 3) / 6 + 1, 1, 1.5))
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw or {})

        # Determine timepoints to plot
        ntpts = min(self.ntpts, max_timepoints)
        t_indices = np.linspace(0, ntpts-1, ntpts, dtype=int)

        # Time vector
        yearvec = self.yearvec
        y_scaling = plot_kw.pop('y_scaling', 0.9)

        # Do the plotting
        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if k.startswith(key)}

            # Get the figure
            if fig is None:
                fig, axs = plt.subplots(1, len(flat), figsize=figsize, **fig_kw)
                if len(flat) == 1:
                    axs = [axs]
                else:
                    axs = axs.flatten()
            else:
                axs = fig.axes
                if not sc.isiterable(axs):
                    axs = [axs]

            # Do the plotting
            for ax, (key, res) in zip(axs, flat.items()):
                # Loop through the selected time points and create kernel density estimates
                for idx, ti in enumerate(t_indices):
                    data_ti = res.values[ti, :]
                    if res.values[ti, :].sum() == 0:
                        continue  # Skip plotting if no data
                    try:
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100,
                                                     p=res.values[ti, :] / res.values[ti, :].sum())
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_ti_scaled = res.values[ti, :] / res.values[ti, :].max()
                        ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, color='#2f72de', alpha=0.3)
                        ax.bar(self.age_bin_centers, data_ti_scaled, bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white")
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except:
                        pass

                # Labels and annotations
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                # Set the y-axis (time) labels
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel('Year')
                title = res.label if hasattr(res, 'label') else key
                ax.set_title(title)
    
        sc.figlayout(fig=fig)
        return fig


class StatesConsistencyMonitor(ss.Module):
    """
    Analyzer to track consistency of states within the simulation.
    Ensures that states are mutually exclusive and collectively exhaustive.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def step(self):
        """No action needed each step."""
        return

    def finalize(self):
        """Perform consistency checks after the simulation has run."""
        typ = self.sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Asymptomatic and Symptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | self.sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        self.success = True
        return
