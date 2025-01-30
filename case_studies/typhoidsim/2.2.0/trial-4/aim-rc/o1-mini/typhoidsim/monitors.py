
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Module, to be executed in a specific
part of the simulation workflow.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take as input empirical data and
perform additional calculations and be used as "components" or "steps" in
an optimization process.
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
        raise NotImplementedError("Plot method must be implemented.")
    
    def to_df(self):
        raise NotImplementedError("to_df method must be implemented.")


class HistogramsByAgeSexMonitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance in the Pakistan simulations with EMOD a value of 0.6 * 0.75 *
    reporting_rate (emod parameter) is used 60% blood culture sensitivity
    and 75% health care seeking. By default scaling=1.0, as if we had
    perfect sampling of the whole population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 101, 5)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{self.age_bins[i]}-{self.age_bins[i+1]}" for i in range(len(self.age_bins)-1)]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.to_record = to_record  # e.g., {"infected": {"path": ("diseases", "infection")}}
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0
        # Attributes that will be set later
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = len(self.age_bin_labels)  # Number of age groups to record
        self.yearvec = None  # This monitor yearvec
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(module=self.name)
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
            "subsample": None  # Not implemented yet
        }
        if self.aggregate_time in aggregation_functions:
            if self.resampling_period is None:
                self.monitor_step = 1
                self.monitor_period = sim.pars.dt
            else:
                self.monitor_step = int(round(self.resampling_period / sim.pars.dt))
                self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt
            self.agg_func = None

        # Output year vector
        self.yearvec = np.arange(self.record_from, self.record_until + self.monitor_period, self.monitor_period) if (self.record_from and self.record_until) else np.arange(sim.pars.start, sim.pars.stop, self.monitor_period)

        # Get the probability input into a format compatible with timepoints
        self.prob = np.ones(len(self.yearvec)) * self.scaling  # Default, can be updated via 'prob' parameter

        if self.to_record is None:
            # Default variables to record
            self.to_record = {
                "infected": {"path": ("diseases", "infection")},
                "prepatent": {"path": ("diseases", "infection")},
                "acute": {"path": ("diseases", "infection")},
                "subclinical": {"path": ("diseases", "infection")},
                "chronic": {"path": ("diseases", "infection")},
                "recovered": {"path": ("diseases", "infection")},
                "alive": {"path": ("people", "alive")}
            }
        
        # Initialize stocks for each attribute
        self.init_stocks()
        
        # Configure recording functions
        self.configure_recording_functions()
        
        return
    
    def init_stocks(self):
        """ Initialize the stocks based on to_record """
        if self.aggregate_sex:
            sexes = ["b"]  # aggregate both sexes
        else:
            sexes = ["f", "m"]
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Will not be able to record {attrname} because 'path' is missing the `to_record` configuration dictionary.")
            path = specs["path"]
            label = specs.get("label", attrname)
            res_dtype = float  # Assuming float
            stock_labels = [f"{sex}_{label}" for sex in sexes]
            for stock_name in stock_labels:
                self.stocks += [ss.Result(name=self.name,
                                          label=stock_name,
                                          shape=(len(self.yearvec), self.nags),
                                          dtype=res_dtype,
                                          scale=False,)]
        self.results = ss.Results(module=self.name)
        return

    def set_observation_interval(self, sim):
        """ Set the observation period """
        if self.record_from is None and self.record_until is None:
            self.record_from = sim.pars.start
            self.record_until = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            self.record_from = max(self.record_from, sim.pars.start)
            self.record_until = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            self.record_from = sim.pars.start
            self.record_until = min(self.record_until, sim.pars.stop)
        else:
            self.record_from = max(self.record_from, sim.pars.start)
            self.record_until = min(self.record_until, sim.pars.stop)
        return

    def set_network_states(self, upper_age=None):
        """ Set network states including age of entry into network and participation rates """
        self.set_debut(upper_age=upper_age)
        self.set_participation(upper_age=upper_age)
        return

    def set_participation(self, upper_age=None):
        """ Set people who will participate in the network at some point """
        people = self.sim.people
        if upper_age is None:
            uids = people.auids
        else:
            uids = (people.age < upper_age).uids
        self.participant[uids] = self.pars.participation.rvs(uids)  # Should be CRN safe?

    def set_debut(self, upper_age=None):
        """ Set debut age """
        people = self.sim.people
        if upper_age is None:
            uids = people.auids
        else:
            uids = (people.age < upper_age).uids
        self.debut[uids] = self.pars.debut.rvs(len(uids))  # Just pass len(uids) as this network is not crn safe anyway

    def init_post(self):
        super().init_post()
        self.set_network_states()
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

    def _record_fm(self, f_vals, m_vals, stock_name):
        """ Record female and male counts into their respective stocks """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """ Record aggregated (both sexes) counts into the stock """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """ Apply counts separately for females and males """
        ti = sim.t.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_females = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs.get("path")
            if attrpath is None or len(attrpath) != 2:
                raise ValueError(f"Invalid path configuration for {attrname}. Expected a tuple of (module, attribute).")
            mod, attr = attrpath
            try:
                vals = getattr(getattr(sim, mod), attr)
            except AttributeError:
                raise ValueError(f"Path ({mod}, {attr}) does not exist in the simulation.")

            if attrname.startswith("ti_"):
                # New cases occurring at this timestep
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # Cumulative cases
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            if len(f_uids) > 0:
                f_hist, _ = np.histogram(sim.people.age[f_uids], bins=self.age_bins)
                f_vals = self.scaling * f_hist
            else:
                f_vals = np.zeros(self.nags)
            
            if len(m_uids) > 0:
                m_hist, _ = np.histogram(sim.people.age[m_uids], bins=self.age_bins)
                m_vals = self.scaling * m_hist
            else:
                m_vals = np.zeros(self.nags)

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """ Apply aggregated counts for both sexes together """
        ti = sim.t.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs.get("path")
            if attrpath is None or len(attrpath) != 2:
                raise ValueError(f"Invalid path configuration for {attrname}. Expected a tuple of (module, attribute).")
            mod, attr = attrpath
            try:
                vals = getattr(getattr(sim, mod), attr)
            except AttributeError:
                raise ValueError(f"Path ({mod}, {attr}) does not exist in the simulation.")

            if attrname.startswith("ti_"):
                # New cases occurring at this timestep
                b_uids = ((vals == ti) & living_folks).uids
            else:
                # Cumulative cases
                b_uids = (vals & living_folks).uids

            if len(b_uids) > 0:
                b_hist, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)
                b_vals = self.scaling * b_hist
            else:
                b_vals = np.zeros(self.nags)

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def sample(self, sim):
        """ Sample counts based on the configured sampling method """
        if (self.aggregate_time is None) or (self.aggregate_time == "subsample"):
            self._default_sampling(sim)
        else:
            self._aggregate_sampling(sim)
        return

    def _default_sampling(self, sim):
        """ Default sampling method: apply at specified monitor steps """
        if self.monitor_step > 0 and (sim.t.ti % self.monitor_step == 0):
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """ Aggregate sampling method: store all counts and aggregate at the end """
        self._apply(sim)
        self.ti += 1
        return

    def apply(self, sim):
        """ Apply the sampling process within the observation interval """
        if (sim.t.year >= self.record_from) and (sim.t.year <= self.record_until):
            self.sample(sim)
        return

    def finalize(self):
        """ Finalize the monitor by aggregating results """
        super().finalize()
        self.finalize_results()
        return

    def finalize_results(self):
        """ Aggregate stocks into the results """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        return

    def aggregate(self, vals):
        """ Apply aggregation function, if any """
        if self.agg_func is None:
            return vals
        remainder = len(vals) % self.monitor_step
        if remainder != 0:
            main_data = vals[:-remainder].reshape(-1, self.monitor_step, self.nags)
            aggregate_main = self.agg_func(main_data, axis=1)
            aggregate_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([aggregate_main, aggregate_remainder])
        else:
            reshaped_data = vals.reshape(-1, self.monitor_step, self.nags)
            return self.agg_func(reshaped_data, axis=1)

    def to_df(self):
        """ Transform results to a pandas dataframe """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ag_idx in range(self.nags):
                data = {
                    "label": res_name,
                    "count": res_value[:, ag_idx],
                    "age_bin_lb": self.age_bins[ag_idx],
                    "age_bin_ub": self.age_bins[ag_idx + 1],
                    "age_bin_label": self.age_bin_labels[ag_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        if dfs:
            df = pd.concat(dfs, axis=0)
        else:
            df = pd.DataFrame()
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the monitor after the simulation has run

        Args:
            key (str): the results key to plot (by default, all)
            t_index (int/list): the time indices in the monitor's yearvec to plot
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.figure()``
            plot_kw (dict): passed to ``plt.plot()``
        """
        # Check that results are ready
        self.check_results_ready('Please run the sim before plotting')

        # Configuration for plotting
        if plot_kw is None:
            plot_kw = {}
        n_plots = len(self.results) - 1  # Exclude 'yearvec'
        if self.aggregate_sex:
            n_plots = len(self.results) / 2  # Half for female and half for male
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        n_rows = int(np.ceil(n_plots / n_cols))
        if fig is None:
            fig, axs = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 6 * n_rows))
            if n_cols ==1 and n_rows ==1:
                axs = np.array([axs])
            else:
                axs = axs.flatten()
        else:
            axs = fig.axes
        if not sc.isiterable(axs):
            axs = [axs]

        # Plot each result
        for ax, (res_name, res) in zip(axs, self.results.items()):
            if res_name == "yearvec":
                continue
            if key and not res_name.startswith(key):
                continue
            if t_index is not None:
                res_to_plot = res.values[t_index, :]
            else:
                res_to_plot = res.values
            for ag_idx in range(self.nags):
                ax.bar(self.age_bin_centers, res_to_plot[:, ag_idx], width=np.diff(self.age_bins), label=self.age_bin_labels[ag_idx])
            ax.set_title(res.label)
            ax.set_xlabel('Age Bin')
            ax.set_ylabel('Count')
            ax.legend()
            ax.grid(True)
        
        # Remove unused subplots
        for ax in axs[len(self.results)-1:]:
            fig.delaxes(ax)
        
        sc.figlayout(fig=fig)
        fig.suptitle(self.label, fontsize=16)
        return ss.return_fig(fig)

    def plot_waterfall(self, key=None, max_timepoints=16,  fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (ie, number of new acute cases) with respect to age.

        Args:
            key (str): the results key to plot (by default, all)
            max_timepoints (int, optional): The maximum number of timepoints to plot, defaults to 16.
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.figure()``
            plot_kw (dict): passed to ``plt.plot()``

        Returns:
            figure handle

        The function uses kernel density estimation to visualize the data. If there's no data for a specific age group
        at a given time step, it gracefully handles the absence without plotting erroneous bars.
        """
        from scipy.stats import gaussian_kde

        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')

        n_cols = int(np.ceil(np.sqrt(len(flat))))  # Number of columns of axes
        n_rows = int(np.ceil(len(flat) / n_cols))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1,
                                 1.5)  # Scale the default figure size based on the number of rows and columns
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        # Determine time indices to plot
        ntpts = len(self.yearvec)
        if ntpts < max_timepoints:
            t_indices = np.arange(ntpts)
        else:
            t_indices = np.linspace(0, ntpts-1, max_timepoints, dtype=int)

        # Time vector
        yearvec = self.yearvec
        y_scaling = plot_kw.get('y_scaling', 0.9)

        # Do the plotting
        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"}

            # Get the figure
            if fig is None:
                fig, axs = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 6 * n_rows))
                if n_cols ==1 and n_rows ==1:
                    axs = np.array([axs])
                else:
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Do the plotting
            for ax, (res_name, res) in zip(axs, flat.items()):
                # Loop through the selected time points and create kernel density estimates
                for idx, ti in enumerate(t_indices):
                    data_ti = res.values[ti, :]
                    if np.sum(data_ti) == 0:
                        continue  # Skip if no data for this age group
                    try:
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100,
                                                     p=data_ti/data_ti.sum())
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        data_scaled = data_ti / data_ti.max()
                        ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, color='#2f72de', alpha=0.3)
                        ax.bar(self.age_bin_centers, data_scaled, bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white")
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except Exception as e:
                        sc.printv(f"Skipping plotting for timestep {ti} due to error: {e}", level=1, verbose=self.sim.pars.verbose)

                # Labels and annotations
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                # Set the y-axis (time) labels
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel('Year')
                title = getattr(res, 'label', res_name)
                ax.set_title(title)
                ax.grid(True)
        
        # Remove unused subplots
        for ax in axs[len(flat):]:
            fig.delaxes(ax)
        
        sc.figlayout(fig=fig)
        fig.suptitle(self.label, fontsize=16)
        return ss.return_fig(fig)


class StatesConsistencyMonitor(Monitor):
    """
    Analyzer to track consistency among different states.

    Ensures that mutually exclusive states do not overlap and that collectively
    exhaustive states cover the entire population.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return
    
    def step(self):
        """ Perform consistency checks at each timestep """
        self.apply(self.sim)
        return
    
    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        # Example for SIR-like models: susceptible and infected should not overlap, and cover all alive
        # This can be customized based on simulation's disease states
        
        # Example: Assuming 'susceptible', 'infected', and 'recovered' states
        susceptible = sim.people.susceptible
        infected = sim.people.infected
        recovered = sim.people.recovered
        alive = sim.people.alive
        
        # Mutually exclusive
        mut_exc_1 = not ((susceptible & infected) | (susceptible & recovered) | (infected & recovered)).any()
        mut_exc_2 = not (infected & recovered).any()

        if not mut_exc_1:
            raise ValueError('Susceptible, Infected, and Recovered states should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('Infected and Recovered states should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = ((susceptible | infected | recovered | ~alive).all())
    
        if not coll_exh:
            raise ValueError('Susceptible, Infected, Recovered, and Dead states should be collectively exhaustive but are not.')

        # Update success status
        if not (mut_exc_1 and mut_exc_2 and coll_exh):
            self.success = False
        return
    
    def finalize_results(self):
        """ Record whether the states were consistent """
        super().finalize_results()
        self.results['states_consistent'] = self.success
        return
    
    def to_df(self):
        """ Convert results to dataframe """
        return pd.DataFrame({'states_consistent': [self.success]})
    
    def plot(self):
        """ Plotting is not applicable for consistency monitor """
        raise NotImplementedError("Cannot plot StatesConsistencyMonitor as it records only a single success/failure outcome.")
