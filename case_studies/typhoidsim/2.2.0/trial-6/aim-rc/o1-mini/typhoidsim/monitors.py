
"""
Define passive observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers to integrate seamlessly
within the simulation workflow.

This module emphasizes a functional distinction between classes that
only subsample and/or aggregate simulated data (monitors), and classes
that can optionally take empirical data as input and perform additional
calculations for optimization purposes.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


__all__ = ["StatesConsistencyMonitor", "HistogramsByAgeSexMonitor"]


class StatesConsistencyMonitor(ss.Analyzer):
    """
    Analyzer to ensure consistency of disease states.
    
    This monitor checks that:
      1. Individual Boolean States are mutually exclusive.
      2. Symptomatic and asymptomatic states are mutually exclusive.
      3. Susceptible and infected states are mutually exclusive.
      4. Unexposed and infected states are mutually exclusive.
      5. All states are collectively exhaustive.
    
    Raises:
        ValueError: If any inconsistency is detected in the disease states.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.define_results(
            ss.Result('success', dtype=bool, label='States Consistency Check', scale=False)
        )
        self.success = True
        return
    
    def step(self):
        """
        Check the consistency of disease states during each timestep.
        
        Raises exceptions if inconsistencies are found.
        """
        # Retrieve the specific disease module; replace 'typhoid' with your disease name if different
        disease = self.sim.diseases.typhoid
    
        # 1. Check mutual exclusivity among all main states
        mut_exc_1 = ~(disease.unexposed & disease.susceptible & disease.prepatent & 
                      disease.acute & disease.subclinical & disease.chronic & disease.recovered).any()
        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')
    
        # 2. Check mutual exclusivity between symptomatic and asymptomatic states
        mut_exc_2 = ~(disease.asymptomatic & disease.symptomatic).any()
        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')
    
        # 3. Check mutual exclusivity between susceptible and infected states
        mut_exc_3 = ~(disease.susceptible & disease.infected).any()
        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')
    
        # 4. Check mutual exclusivity between unexposed and infected states
        mut_exc_4 = ~(disease.unexposed & disease.infected).any()
        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')
    
        # 5. Check collective exhaustiveness of all states
        coll_exh = (disease.unexposed | disease.susceptible | disease.prepatent | 
                    disease.acute | disease.subclinical | disease.chronic | 
                    disease.recovered | self.sim.people.dead).all()
        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')
    
        # If all checks pass, record success
        self.success = True
        self.results['success'][self.ti] = self.success
        return


class HistogramsByAgeSexMonitor(ss.Analyzer):
    """
    Analyzer to record and visualize histograms of disease states by age and sex.
    
    This monitor aggregates counts of specified disease states across defined
    age groups and sexes at each timestep. It supports scaling factors to adjust
    counts based on real-world sampling/testing imperfections and can aggregate
    data over time and/or sexes.
    
    Args:
        age_bins (array-like, optional): Bin edges for age groups. Default is [0, 5, 10, ..., 100].
        age_bin_labels (list of str, optional): Labels for age groups. If None, labels are auto-generated from age_bins.
        to_record (dict, optional): Dictionary specifying which attributes to record, 
                                     mapping attribute name to a dict with 'path' and optional 'label'.
                                     If None, defaults to a predefined set of disease states.
        record_from (float, optional): Start year to begin recording data.
        record_until (float, optional): End year to stop recording data.
        aggregate_sex (bool, optional): Whether to aggregate data across sexes.
        aggregate_time (str, optional): Aggregation method over time (e.g., 'mean', 'sum').
        scaling (float, optional): Scaling factor to apply to counts.
        resampling_period (float, optional): Period over which to aggregate data.
        name (str, optional): Name of the monitor.
    """
    
    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False,
                 aggregate_time=None, scaling=1.0, resampling_period=None, name=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = np.array(age_bins) if age_bins is not None else np.arange(0, 105, 5)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{int(self.age_bins[i])}-{int(self.age_bins[i+1])}" for i in range(len(self.age_bins)-1)]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {label: idx for idx, label in enumerate(self.age_bin_labels)}
        
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
    
        # Initialize monitoring parameters
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = len(self.age_bins) - 1
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
    
        # Define what to record if not provided
        if self.to_record is None:
            default_states = ["ti_infected", "infected",
                              "ti_prepatent", "prepatent",
                              "ti_acute", "acute",
                              "ti_subclinical", "subclinical",
                              "ti_chronic", "chronic",
                              "ti_recovered", "recovered"]
            self.to_record = {state: {'path': ("diseases", "typhoid")} for state in default_states}
            self.to_record["alive"] = {'path': ("people", "alive")}
    
        # Define Result objects per attribute and sex
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            path = specs["path"]
            label = specs.get("label", attrname)
            res_dtype = float  # Assuming counts are float
    
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti_", "new_")
            else:
                attrlbl = f"n_{attrname}"
    
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl
    
            sexes = ["b"] if self.aggregate_sex else ["f", "m"]
            for sex in sexes:
                stockname = f"{sex}_{attrlbl}"
                # Initialize stock (unaggregated counts)
                self.stocks += ss.Result(name=self.name, label=stockname,
                                         shape=(1, self.nags), dtype=res_dtype, scale=False)
    
                # Initialize results (aggregated or not)
                self.results += ss.Result(name=self.name, label=stockname,
                                         shape=(1, self.nags), dtype=res_dtype, scale=True)
    
        # Additional yearvec result
        self.results += ss.Result(name=self.name, label="yearvec", shape=(1,),
                                  dtype=float, scale=False)
    
        # Configure the monitor's recording functions
        self.configure_recording_functions()
        return
    
    def init_pre(self, sim):
        """ Initialize observation interval and setup results """
        super().init_pre(sim)
        self.set_observation_interval(sim)
        self.setup_results()
        return
    
    def set_observation_interval(self, sim):
        """ Configure the observation time range based on record_from and record_until """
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
    
        self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
        self.monitor_step = int(round(self.monitor_period / sim.pars.dt))
        self.yearvec = np.arange(start_year, stop_year + self.monitor_period, self.monitor_period)
        self.ntpts = len(self.yearvec)
        self.stock_ntpts = len(np.arange(start_year, stop_year + sim.pars.dt, sim.pars.dt))
        return
    
    def setup_results(self):
        """ Setup aggregation functions and sampling methods """
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.agg_func = aggregation_functions[self.aggregate_time]
            self.sample = self._aggregate_sampling
        else:
            self.agg_func = None
            self.sample = self._default_sampling
        return
    
    def configure_recording_functions(self):
        """ Set up how data is recorded based on aggregation options """
        if self.aggregate_sex:
            self.record = self._record_both_sexes
        else:
            self.record = self._record_separate_sexes
        return
    
    def step(self):
        """
        Record data at specified intervals.
        """
        if self.ti >= len(self.yearvec):
            return  # Stop if beyond the observation period
    
        if (self.ti % self.monitor_step) == 0:
            self.record(sim=self.sim)
        self.ti += 1
        return
    
    def _record_separate_sexes(self, sim):
        """ Record counts separately for females and males """
        peoples = sim.people
        for attrname, specs in self.to_record.items():
            path = specs["path"]
            data = sc.getatattr(peoples, *path, attrname)  # Navigate the path to get data
            if hasattr(data, 'values'):
                data = data.values
    
            # Record for females
            if 'female' in peoples:
                female_uids = data & peoples.female
                counts_f = self.scaling * np.histogram(peoples.age[female_uids], bins=self.age_bins)[0]
                self.results[f"f_n_{self.attrname_to_stockname[attrname]}"][self.ti, :] = counts_f
    
            # Record for males
            if 'male' in peoples:
                male_uids = data & peoples.male
                counts_m = self.scaling * np.histogram(peoples.age[male_uids], bins=self.age_bins)[0]
                self.results[f"m_n_{self.attrname_to_stockname[attrname]}"][self.ti, :] = counts_m
    
        # Record the current year
        self.results["yearvec"][self.ti] = self.yearvec[self.ti]
        return
    
    def _record_both_sexes(self, sim):
        """ Record aggregated counts across both sexes """
        peoples = sim.people
        for attrname, specs in self.to_record.items():
            path = specs["path"]
            data = sc.getatattr(peoples, *path, attrname)  # Navigate the path to get data
            if hasattr(data, 'values'):
                data = data.values
    
            # Aggregate across sexes
            counts = self.scaling * np.histogram(peoples.age[data], bins=self.age_bins)[0]
            self.results[f"b_n_{self.attrname_to_stockname[attrname]}"][self.ti, :] = counts
    
        # Record the current year
        self.results["yearvec"][self.ti] = self.yearvec[self.ti]
        return
    
    def finalize(self):
        """ Finalize results after simulation run """
        # Aggregate results if aggregation function is set
        if self.agg_func:
            for stock in self.stocks:
                aggregated_data = self.agg_func(self.stocks[stock.name][:], axis=0)
                self.results[stock.name][:] = aggregated_data
        super().finalize()
        return
    
    def to_df(self):
        """ Convert stored results to a Pandas DataFrame """
        return self.results.to_df()
    
    def plot(self, fig=None, style='fancy', fig_kw=None, plot_kw=None, scatter_kw=None, **kwargs):
        """
        Plot the recorded histograms.
        
        Args:
            fig (Figure, optional): Matplotlib figure to plot on. If None, creates a new figure.
            style (str, optional): Plotting style to use (default: 'fancy').
            fig_kw (dict, optional): Keyword arguments for the figure.
            plot_kw (dict, optional): Keyword arguments for the plot.
            scatter_kw (dict, optional): Keyword arguments for scatter plots (if any).
            kwargs (dict): Additional keyword arguments passed to the plotting functions.
        
        Returns:
            Figure: The Matplotlib figure object.
        """
        return self.results.plot(fig=fig, style=style, fig_kw=fig_kw, plot_kw=plot_kw,
                                 scatter_kw=scatter_kw, **kwargs)
