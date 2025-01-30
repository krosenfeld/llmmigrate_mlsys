
# FILENAME: starsim/analyzers.py
"""
Define passive observation methods compatible with the starsim library.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt

__all__ = ["StatesConsistencyMonitor", "HistogramsByAgeSexMonitor"]


class StatesConsistencyMonitor(ss.Analyzer):
    """
    Analyzer to ensure that disease states are mutually exclusive and collectively exhaustive.
    
    Raises:
        ValueError: If mutually exclusive or collectively exhaustive conditions are violated.
    """
    
    def __init__(self, name='states_consistency_monitor', **kwargs):
        super().__init__(name=name, **kwargs)
        return
    
    def step(self):
        """
        Executes the consistency checks at each timestep.
        """
        # Retrieve the disease module (e.g., 'typhoid') from the simulation
        disease = self.sim.diseases.get('typhoid', None)
        if disease is None:
            raise ValueError('Disease "typhoid" not found in the simulation modules.')
        
        # Check for mutually exclusive states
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
    
        # Check for collectively exhaustive states
        coll_exh = (disease.unexposed | disease.susceptible | disease.prepatent | disease.acute |
                    disease.subclinical | disease.chronic | disease.recovered | self.sim.people.dead).all()
    
        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')
    
        return
    
    def plot(self):
        """ Override plot method; not implemented for this Analyzer."""
        raise NotImplementedError('StatesConsistencyMonitor does not support plotting.')
    
    def to_df(self):
        """ Override to_df method; not implemented for this Analyzer."""
        raise NotImplementedError('StatesConsistencyMonitor does not support to_df.')


class HistogramsByAgeSexMonitor(ss.Analyzer):
    """
    Analyzer to record and store histograms of agent counts by age and sex each timestep.
    
    Args:
        age_bins (array-like, optional): Edges of the age bins. Defaults to [0, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105].
        age_bin_labels (list of str, optional): Labels for the age bins. If None, auto-generated based on age_bins.
        to_record (dict, optional): States to record, with state names as keys and
            dictionaries containing 'path' to the state.
        record_from (float, optional): Starting year to record. If None, starts from simulation start.
        record_until (float, optional): Ending year to record. If None, ends at simulation stop.
        aggregate_sex (bool, optional): Whether to aggregate counts across sexes.
        aggregate_time (str, optional): Method to aggregate data over time. Options include 'mean', 'median', 'last', 'sum'.
        scaling (float, optional): Scaling factor for counts to account for sampling.
        resampling_period (float, optional): The time period over which to resample counts.
        name (str, optional): Name of the monitor.
    """
    
    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__(name=name if name else 'histograms_by_age_sex_monitor')
        
        # Define age bins
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 100, 10)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{self.age_bins[i]}-{self.age_bins[i+1]}" for i in range(len(self.age_bins)-1)]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:])/2.0
        self.age_bin_lbl_to_idx = {label: idx for idx, label in enumerate(self.age_bin_labels)}
    
        # Recording parameters
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.scaling = scaling
        self.resampling_period = resampling_period
    
        # Initialize internal variables
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = len(self.age_bins) -1
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
    
        # Initialize Results object
        self.stocks = ss.Results(module=self.name)
    
        # Setup results to record
        self._setup_results()
    
        return
    
    def _setup_results(self):
        """
        Initialize Result objects based on the states to record.
        """
        # Define which states to record
        if self.to_record is None:
            # Default states related to infection
            states_of_interest = ["ti_infected", "infected", "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic", "ti_recovered", "recovered", "alive"]
            self.to_record = {state: {'path': ('diseases', 'typhoid')} for state in states_of_interest}
    
        # Initialize Results based on to_record
        for attrname, specs in self.to_record.items():
            path = specs.get('path', None)
            if path is None:
                raise ValueError(f'Path not defined for {attrname} in to_record.')
    
            # Define the label
            if attrname.startswith('ti_'):
                label = f"new_{attrname.replace('ti_', '')}"
            else:
                label = f"n_{attrname}"
    
            # Define columns based on sex aggregation
            sexes = ['f', 'm'] if not self.aggregate_sex else ['b']
            for sex in sexes:
                res_label = f"{sex}_{label}"
                self.results += Result(name=f"{sex}_{attrname}", label=res_label,
                                      shape=(self.ntpts, self.nags),
                                      dtype=int, scale=True)
    
        # Define yearvec result
        self.results += Result(name='yearvec', label='Year', shape=(self.ntpts,), dtype=float, scale=False)
    
        return
    
    def init_pre(self, sim):
        """
        Initialize the monitor with simulation parameters.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)
        self.configure_recording_functions()
        return
    
    def set_observation_interval(self, sim):
        """
        Set the monitoring intervals based on simulation parameters.
        """
        if self.aggregate_time is None:
            self.monitor_step = 1
            self.monitor_period = sim.dt
        else:
            agg_funcs = {"mean": np.mean, "median": np.median, "last": np.max, "sum": np.sum}
            self.agg_func = agg_funcs.get(self.aggregate_time, np.mean)
            self.monitor_step = int(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
    
        # Define yearvec based on record_from and record_until
        if self.record_from is not None and self.record_until is not None:
            self.yearvec = np.arange(self.record_from, self.record_until, self.monitor_period)
        elif self.record_from is not None:
            self.yearvec = np.arange(self.record_from, sim.pars.stop, self.monitor_period)
        elif self.record_until is not None:
            self.yearvec = np.arange(sim.pars.start, self.record_until, self.monitor_period)
        else:
            self.yearvec = sim.t.timevec
    
        # Initialize index
        self.monitor_step_index = 0
        self.ntpts = len(self.yearvec)
        self.stock_ntpts = self.ntpts if self.aggregate_time is None else int(np.ceil(self.ntpts / self.monitor_step))
    
    def configure_recording_functions(self):
        """
        Configure the recording functions based on sex aggregation.
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return
    
    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male counts separately.
        """
        self.stocks[f"f_{stock_name}"][self.monitor_step_index, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.monitor_step_index, :] = m_vals
        return
    
    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) counts.
        """
        self.stocks[f"b_{stock_name}"][self.monitor_step_index, :] = b_vals
        return
    
    def sample(self, sim):
        """
        Sample the current state and record data.
        """
        self._apply(sim)
        self.monitor_step_index +=1
        return
    
    def _default_sampling(self, sim):
        """
        Default sampling method called at each monitoring step.
        """
        if sim.ti % self.monitor_step == 0:
            self.sample(sim)
        return
    
    def _apply_individual_sexes(self, sim):
        """
        Apply the counting for individual sexes.
        """
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_females = sim.people.female & living_folks
    
        for attrname, specs in sorted(self.to_record.items()):
            path = specs.get('path')
            if path is None:
                continue
            module, state = path
            disease_module = getattr(self.sim, module).states.get(state, None)
            if disease_module is None:
                continue
            vals = disease_module.values
    
            if attrname.startswith("ti_"):
                # New cases
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # Current cases
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids
    
            f_counts = self.scaling * np.histogram(self.sim.people.age[f_uids], bins=self.age_bins)[0]
            m_counts = self.scaling * np.histogram(self.sim.people.age[m_uids], bins=self.age_bins)[0]
    
            stockname = self.age_bin_lbl_to_idx.get(attrname, attrname)
            self.record(f_counts, m_counts, stockname)
        return
    
    def _apply_aggregated_sexes(self, sim):
        """
        Apply the counting for aggregated sexes.
        """
        ti = sim.ti
        living_folks = self.sim.people.alive
    
        for attrname, specs in sorted(self.to_record.items()):
            path = specs.get('path')
            if path is None:
                continue
            module, state = path
            disease_module = getattr(self.sim, module).states.get(state, None)
            if disease_module is None:
                continue
            vals = disease_module.values
    
            if attrname.startswith("ti_"):
                # New cases
                b_uids = ((vals == ti) & living_folks).uids
            else:
                # Current cases
                b_uids = (vals & living_folks).uids
    
            b_counts = self.scaling * np.histogram(self.sim.people.age[b_uids], bins=self.age_bins)[0]
    
            stockname = self.age_bin_lbl_to_idx.get(attrname, attrname)
            self.record(b_counts, stockname)
        return
    
    def aggregate(self, vals):
        """
        Aggregate the collected data over time based on the specified aggregation function.
        """
        if self.aggregate_time and self.agg_func:
            reshaped = vals[:self.stock_ntpts - (self.stock_ntpts % self.monitor_step)].reshape(-1, self.monitor_step, self.nags)
            aggregated = self.agg_func(reshaped, axis=1)
            if len(aggregated) < self.ntpts:
                reshaped_remainder = vals[-(self.stock_ntpts % self.monitor_step):].reshape(1, -1, self.nags)
                aggregated = np.vstack([aggregated, self.agg_func(reshaped_remainder, axis=1)])
            return aggregated
        else:
            return vals
    
    def finalize(self):
        """
        Finalize the monitor by aggregating and transferring results.
        """
        # Aggregate and transfer results
        for stock in self.stocks.keys():
            if self.agg_func is not None:
                self.results[stock][:] = self.aggregate(self.stocks[stock][:])
            else:
                self.results[stock][:] = self.stocks[stock][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return
    
    def to_df(self):
        """
        Convert recorded histograms to a pandas dataframe.
        
        Returns:
            pd.DataFrame: A dataframe containing counts by age bin, sex, and year.
        """
        dfs = []
        for res_name, res_values in self.results.items():
            if res_name == 'yearvec':
                continue
            for ag_idx, ag_label in enumerate(self.age_bin_labels):
                for sex in ['f', 'm']:
                    count = self.results[f"{sex}_{res_name}"][:, ag_idx]
                    data = {
                        "label": res_name,
                        "value": count,
                        "age_bin_lb": self.age_bins[ag_idx],
                        "age_bin_ub": self.age_bins[ag_idx+1],
                        "age_bin_label": ag_label,
                        "sex": sex,
                        "year": self.yearvec
                    }
                    df = pd.DataFrame(data)
                    dfs.append(df)
        full_df = pd.concat(dfs, ignore_index=True)
        return full_df
    
    def plot(self, key=None, fig=None, style='fancy', fig_kw=None, plot_kw=None, scatter_kw=None, **kwargs):
        """
        Plot all histograms recorded by the monitor.
        
        Args:
            key (str): The results key to plot. If None, plots all.
            fig (Figure): If provided, plots results into an existing figure.
            style (str): The plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style).
            fig_kw (dict): Additional keyword arguments for the figure.
            plot_kw (dict): Additional keyword arguments for the plot lines.
            scatter_kw (dict): Additional keyword arguments for scatter plots (if plotting data).
            kwargs (dict): Additional keyword arguments passed to matplotlib plotting functions.
        
        Returns:
            matplotlib.figure.Figure: The figure object containing the plots.
        """
        self.check_results_ready('Please run the sim before plotting')
    
        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')
    
        # Set plot parameters
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw if fig_kw else {})
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw if plot_kw else {})
        scatter_kw = sc.mergedicts({'alpha': 0.3, 'color': 'k'}, scatter_kw if scatter_kw else {})
    
        # Get the figure
        if fig is None:
            fig, axs = plt.subplots(nrows=int(np.ceil(len(flat)/n_cols)), ncols=n_cols, figsize=figsize)
            axs = axs.flatten()
        else:
            axs = fig.axes
            if not isinstance(axs, (list, np.ndarray)):
                axs = [axs]
    
        # Plot each histogram
        for ax, (key, res) in zip(axs, flat.items()):
            # Extract sex and attribute from the key
            try:
                sex, attr = key.split('_', 1)
            except ValueError:
                sex, attr = 'unknown', key
    
            # Plot histogram
            ax.bar(self.age_bin_centers, res.values, width=np.diff(self.age_bins), alpha=0.7, label=f"{sex.upper()} {attr}")
            ax.set_xlabel('Age (years)')
            ax.set_ylabel('Count')
            ax.set_title(f"{sex.upper()} {attr}")
            ax.legend()
            sc.commaticks(ax)
            if self.has_dates:
                sc.dateformatter(ax)
            if (res.values.min() >= 0) and (ax.get_ylim()[0] < 0):
                ax.set_ylim(bottom=0)
    
        # Adjust layout
        plt.tight_layout()
        return fig

