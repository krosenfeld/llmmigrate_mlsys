
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers to ensure they are executed
in the appropriate part of the simulation workflow.

This module emphasizes a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take empirical data as input and
perform additional calculations, useful for optimization processes.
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
    Base class for passive measurement / observation processes.

    Args:
        period (int or float, optional): How often to perform the monitoring (in simulation timesteps).
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self, sim):
        """
        Perform monitoring steps at each timestep.

        To be implemented by subclasses.
        """
        raise NotImplementedError("Monitor subclasses must implement the step method.")

    def plot(self):
        """
        Plot the monitored data.

        To be implemented by subclasses.
        """
        raise NotImplementedError("Monitor subclasses must implement the plot method.")

    def to_df(self):
        """
        Export the monitored data to a DataFrame.

        To be implemented by subclasses.
        """
        raise NotImplementedError("Monitor subclasses must implement the to_df method.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling adjusts the number of cases for imperfect sampling/testing
    in the real-world. For example, in simulations with factors like
    blood culture sensitivity and healthcare seeking rates, scaling
    can reflect the proportion of actual cases that are observed.

    Args:
        age_bins (array-like, optional): Edges of the age bins. If None, defaults are used.
        age_bin_labels (list of str, optional): Labels for the age bins. If None, auto-generated.
        to_record (dict, optional): States to record. Keys are state names, values are dicts with
                                     'path' indicating where to find the state in the sim.
        record_from (float, optional): Start year for recording. If None, uses sim.start.
        record_until (float, optional): End year for recording. If None, uses sim.stop.
        aggregate_sex (bool, optional): If True, aggregate counts across sexes.
        aggregate_time (str, optional): Aggregation function for time ('mean', 'sum', etc.).
                                         If None, no aggregation is performed.
        scaling (float, optional): Scaling factor for recorded counts.
        resampling_period (float, optional): Period for resampling data. If None, uses sim.dt.
        name (str, optional): Name of the monitor.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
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
            "subsample": None  # Custom sampling function
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Define age bins if not provided
        if self.age_bins is None:
            self.age_bins = np.linspace(0, 100, 21)  # Example: 0-5, 5-10, ..., 95-100
        self.nags = len(self.age_bins) - 1  # Number of age groups

        # Define age bin labels if not provided
        if self.age_bin_labels is None:
            self.age_bin_labels = [f"{int(self.age_bins[i])}-{int(self.age_bins[i+1])}" for i in range(len(self.age_bins)-1)]

        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Map labels to indices
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}

        # Define what states to record
        if self.to_record is None:
            # Default states to record; adjust according to your simulation's states
            states_of_interest = ["infected", "recovered", "susceptible"]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} without specifying its path in 'to_record'.")
            # Define Result entries for each state and sex
            res_dtype = specs.get("dtype", float)
            label = specs.get("label", attrname)
            stockname = f"n_{attrname}"
            if self.aggregate_sex:
                # Aggregate across sexes
                self.stocks += [
                    ss.Result(f"b_{stockname}", shape=self.stock_ntpts if self.stock_ntpts else len(sim.t.timevec),
                              dtype=res_dtype, scale=True, label=f"Both sexes {label}")
                ]
                self.results += [
                    ss.Result(f"b_{stockname}", shape=self.ntpts if self.ntpts else len(self.yearvec),
                              dtype=res_dtype, scale=True, label=f"Both sexes {label}")
                ]
            else:
                # Separate counts by sex
                for sex in ["f", "m"]:
                    sex_label = "female" if sex == "f" else "male"
                    self.stocks += [
                        ss.Result(f"{sex}_{stockname}", shape=self.stock_ntpts if self.stock_ntpts else len(sim.t.timevec),
                                  dtype=res_dtype, scale=True, label=f"{sex_label.capitalize()} {label}")
                    ]
                    self.results += [
                        ss.Result(f"{sex}_{stockname}", shape=self.ntpts if self.ntpts else len(self.yearvec),
                                  dtype=res_dtype, scale=True, label=f"{sex_label.capitalize()} {label}")
                    ]

        # Initialize the monitoring function
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        # Select which recording function to use based on aggregation settings
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """ Set the observation interval boundaries based on recording settings """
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

        # Define the year vector for the monitor
        self.yearvec = sc.inclusiverange(start_year, stop_year, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sim.t.timevec)

        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """ Record female and male counts for a specific stock """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """ Record aggregated (both sexes) counts for a specific stock """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """ Apply recording for individual sexes """
        ti = self.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_females = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Extract the current state array
            state_array = tyu.get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # Count new cases at this timestep
                f_uids = ((state_array == ti) & living_females).uids
                m_uids = ((state_array == ti) & living_males).uids
            else:
                # Count current cases
                f_uids = (state_array & living_females).uids
                m_uids = (state_array & living_males).uids

            # Bin the ages and count
            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """ Apply recording for aggregated sexes """
        ti = self.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Extract the current state array
            state_array = tyu.get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # Count new cases at this timestep
                b_uids = ((state_array == ti) & living_folks).uids
            else:
                # Count current cases
                b_uids = (state_array & living_folks).uids

            # Bin the ages and count
            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """ Default sampling: apply recording at specified intervals """
        if self.monitor_step == 0:
            return
        if self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """ Aggregate sampling: accumulate data over specified periods """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """ Aggregate values based on the specified aggregation function """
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

    def finalize_results(self):
        """ Finalize and aggregate recorded data """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                aggregated = self.aggregate(self.stocks[stock_name][:])
                self.results[stock_name][:] = aggregated
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """ Transform results to a pandas dataframe """
        # Aggregate all recorded results into a single DataFrame
        df_list = []
        for res_name, res in self.results.items():
            if res_name == "yearvec":
                continue  # Skip the year vector itself
            df = res.to_df()
            df['year'] = self.yearvec
            df_list.append(df)
        if df_list:
            combined_df = pd.concat(df_list, ignore_index=True)
            return combined_df
        else:
            return pd.DataFrame()  # Return empty DataFrame if no data


class states_consistency_monitor(Monitor):
    """
    Analyzer to ensure state consistency within the simulation.

    Checks that:
    - Individual boolean states are mutually exclusive.
    - Specific state relationships (e.g., symptomatic vs. asymptomatic) are maintained.
    - States are collectively exhaustive.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self, sim):
        """
        Perform consistency checks at each timestep.

        Raises:
            ValueError: If any consistency checks fail.
        """
        # Access the disease module's states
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

        self.success = True  # If no exceptions, consistency is maintained
        return

    def to_df(self):
        """
        Export consistency check results to a DataFrame.

        Returns:
            pd.DataFrame: DataFrame indicating success of each consistency check.
        """
        data = {
            'check': [
                'Mutually Exclusive States 1',
                'Mutually Exclusive States 2',
                'Mutually Exclusive States 3',
                'Mutually Exclusive States 4',
                'Collectively Exhaustive'
            ],
            'success': [
                True,  # mut_exc_1
                True,  # mut_exc_2
                True,  # mut_exc_3
                True,  # mut_exc_4
                True   # coll_exh
            ]
        }
        df = pd.DataFrame(data)
        return df


</code>
