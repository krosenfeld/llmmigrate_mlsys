
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers anyway because they need
to be executed in a specific part of the simulation workflow.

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


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.
    
    Args:
        period (float or None): The period at which to record results
        kwargs: Passed to ss.Analyzer
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """ Initialize the monitor before the simulation starts """
        super().init_pre(sim)
        return

    def plot(self):
        """ Plot the monitor results """
        raise NotImplementedError("Plot method not implemented for this monitor.")

    def to_df(self):
        """ Convert the monitor results to a pandas DataFrame """
        raise NotImplementedError("to_df method not implemented for this monitor.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance in the Pakistan simulations with EMOD a value of 0.6 * 0.75 *
    reporting_rate (emod parameter) is used for 60% blood culture sensitivity
    and 75% health care seeking. By default scaling=1.0, as if we had
    perfect sampling of the whole population.
    """
    
    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None, **kwargs):
        super().__init__(**kwargs)
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 100, 5)  # Default age bins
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
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = None  # Number of age groups to record
        self.yearvec = None  # This monitor yearvec
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        """ Initialize the monitor before the simulation starts """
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
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)  # Number of time points in the final result arrays
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # Number of time points for the internal stock arrays

        self.nags = len(self.age_bins) - 1  # Number of age groups

        if self.age_bin_labels is None:
            # Generate age bin labels if not provided
            self.age_bin_labels = [f"{int(self.age_bins[i])}-{int(self.age_bins[i+1])-1}" for i in range(len(self.age_bins)-1)]

        # Save a mapping between human readable age bin label and column index in the results array
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        if self.to_record is None:
            # Define which states to record; paths are tuples to access the states in modules
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: {"path": ("diseases", "typhoid", state)} for state in states_of_interest}
            alive_dict = {"alive": {"path": ("people", "alive")}}
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} because 'path' is missing in the `to_record` configuration dictionary.")

            res_dtype = specs["dtype"] if "dtype" in specs else float
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            if self.aggregate_sex:
                sexes = ["b"]   # aggregate both sexes
            else:
                sexes = ["f", "m"]
            for sex in sexes:
                self.stocks += [ss.Result(f"{sex}_{attrlbl}",
                                           shape=(self.stock_ntpts, self.nags),
                                           dtype=res_dtype,
                                           scale=False,
                                           label=f"{sex}_{reslbl}"),]

                self.results += [
                    ss.Result(f"{sex}_{attrlbl}",
                              shape=(self.ntpts, self.nags),
                              dtype=res_dtype,
                              scale=True,
                              label=f"{sex}_{reslbl}"), ]

        # Add year vector to the results
        self.results += [ss.Result("yearvec",
                                   shape=(self.ntpts,),
                                   dtype=float,
                                   scale=False,
                                   label="Calendar years (float representation)"), ]

        # Configure the monitor's recording functions
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Configure how the results will be recorded """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Set the time period over which observation occurs.
        
        Args:
            sim (Sim): The simulation object
        """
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
        """ Record female and male values """
        self.stocks[f"m_{stock_name}"].values[self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"].values[self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """ Record both sexes combined values """
        self.stocks[f"b_{stock_name}"].values[self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """ Apply recording for individual sexes """
        ti = self.ti
        people = sim.people
        living = people.alive
        living_males = people.male & living
        living_females = people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Access the state via the path
            vals = sim.get_state(attrpath)  # Implement get_state in Sim to traverse the path
            
            if attrname.startswith("ti_"):
                f_uids = ((vals == sim.t.year) & living_females).uids
                m_uids = ((vals == sim.t.year) & living_males).uids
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
        """ Apply recording for aggregated sexes """
        ti = self.ti
        people = sim.people
        living = people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Access the state via the path
            vals = sim.get_state(attrpath)
            if attrname.startswith("ti_"):
                b_uids = ((vals == sim.t.year) & living).uids
            else:
                b_uids = (vals & living).uids

            # Histogram counts
            b_counts, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)

            # Apply scaling
            b_vals = self.scaling * b_counts

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """ Default sampling method: record at specified monitor_step """
        if self.monitor_step and self.monitor_period:
            if self.ti % self.monitor_step == 0:
                self._apply(sim)
                self.ti += 1
        else:
            # Always apply
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """ Aggregate sampling method: record all timepoints then aggregate at the end """
        # Assuming aggregation is done during finalize
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """ Aggregate the values based on the aggregation function """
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
        """ Apply the monitor if within the observation interval """
        current_year = sim.t.year  # Assuming sim.t.year gives the current simulation year
        if self.record_from <= current_year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """ Finalize and aggregate the results """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name].values[:] = self.aggregate(self.stocks[stock_name].values[:])
            else:
                self.results[stock_name].values[:] = self.stocks[stock_name].values[:]
        self.results["yearvec"].values[:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """ Transform monitor results into a pandas DataFrame """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value.values[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0, ignore_index=True)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the monitor.

        Args:
            key (str): the results key to plot (by default, all)
            t_index (int/list): the time index or list of time indices in the monitor's yearvec to plot
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.figure()``
            plot_kw (dict): passed to ``plt.plot()``
        """
        if t_index is None:
            # Select a few timepoints evenly distributed across the simulation
            num_plots = min(5, self.ntpts)
            t_index = np.linspace(0, self.ntpts-1, num=num_plots, dtype=int)
        elif isinstance(t_index, int):
            t_index = [t_index]
        elif isinstance(t_index, list):
            t_index = t_index
        elif isinstance(t_index, np.ndarray):
            t_index = t_index.tolist()
        else:
            raise ValueError("t_index must be an int, list, or np.ndarray")

        # Prepare the results to plot
        flat = self.results.flatten()
        flat.pop('yearvec', None)  # Remove yearvec if present

        # Set figure defaults
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = (8, 6)
        figsize = np.array(default_figsize) * min(1.5, n_cols / 3)
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw or {})

        # Get or create the figure
        if fig is None:
            fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=fig_kw['figsize'], squeeze=False)
            axs = axs.flatten()
        else:
            axs = fig.axes
        if not sc.isiterable(axs):
            axs = [axs]

        # Plot each result
        for ax, (key, res) in zip(axs, flat.items()):
            for ti in t_index:
                ax.bar(self.age_bin_centers, res.values[ti, :], 
                       width=np.diff(self.age_bins), alpha=0.3, label=f"t={self.yearvec[ti]:.1f}")
                if ti in t_index:
                    ax.plot(self.age_bin_centers, res.values[ti, :], **plot_kw)
            ax.set_title(res.label)
            ax.set_xlabel('Age (years)')
            ax.set_ylabel('Count')
            ax.legend()

        plt.tight_layout()
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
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

        The function generates uses kernel density estimation to visualize the data. If there's no data for the
        min/max age specified for a specific time step (i.e., there are no agents in that age group), it adds a
        textbox. This is an edge case that can happen for a simulation with very few agents and a very narrow
        age group.
        """
        from scipy.stats import gaussian_kde

        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        # Determine timepoints to plot
        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0,  ntpts-1, ntpts, dtype=int)

        # Time vector
        yearvec = self.yearvec
        y_scaling = plot_kw.get('y_scaling', 0.9)  # Adjustable via plot_kw if needed

        # Set figure defaults
        fig_kw = sc.mergedicts({'figsize': (12, 8)}, fig_kw or {})
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw or {})

        # Get or create the figure
        if fig is None:
            fig, axs = plt.subplots(nrows=1, ncols=len(flat), figsize=fig_kw['figsize'], squeeze=False)
            axs = axs.flatten()
        else:
            axs = fig.axes

        # Plot each result
        for ax, (key, res) in zip(axs, flat.items()):
            for idx, ti in enumerate(t_indices):
                data_ti = res.values[ti, :]
                try:
                    # Resample data according to counts
                    resamples = np.repeat(self.age_bin_centers, data_ti.astype(int))
                    kde = gaussian_kde(resamples)
                    kde_data = kde(self.age_bin_centers)
                    if kde_data.max() > 0:
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                    counts_normalized = data_ti / data_ti.sum() if data_ti.sum() > 0 else data_ti
                    counts_scaled = counts_normalized + y_scaling*idx
                    ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, alpha=0.3, label=f"t={yearvec[ti]:.1f}")
                    ax.plot(self.age_bin_centers, kde_data, linewidth=2)
                except:
                    # Handle cases with no data
                    ax.text(0.5, 0.9 - 0.05*idx, "No Data", horizontalalignment='center', transform=ax.transAxes)
            ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
            ax.set_xlabel('Age (years)')
            ax.set_ylabel('Scaled Count')
            ax.set_title(res.label)
            ax.legend()

        plt.tight_layout()
        return fig
    

class states_consistency_monitor(Monitor):
    """
    Analyzer to ensure that state variables are consistent -- used for debugging purposes.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        """ Update the results after each simulation step """
        self.apply(sim)
        return

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        Raises exceptions if inconsistencies are found.
        """
        disease = sim.diseases['typhoid']
        # Assuming disease has attributes like unexposed, susceptible, prepatent, etc., as BoolArrs

        # Mutually exclusive estates
        mut_exc_1 = ~(disease.unexposed & disease.susceptible & disease.prepatent & disease.acute &
                      disease.subclinical & disease.chronic & disease.recovered).any()
        mut_exc_2 = ~(disease.asymptomatic & disease.symptomatic).any()
        mut_exc_3 = ~(disease.susceptible & disease.infected).any()
        mut_exc_4 = ~(disease.unexposed & disease.infected).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (disease.unexposed | disease.susceptible | disease.prepatent | disease.acute |
                    disease.subclinical | disease.chronic | disease.recovered | sim.people.dead
                    ).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        # Final check
        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return
