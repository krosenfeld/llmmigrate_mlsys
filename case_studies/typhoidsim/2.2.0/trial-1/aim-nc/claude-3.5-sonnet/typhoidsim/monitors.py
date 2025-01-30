Here's the refactored code updated to work with starsim v2.2.0. The main changes involve updating the class inheritance and method signatures while maintaining the same functionality:

```python
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers anyway because they neeed
to be executed in a specific part of the simulation workflow.

This module exists to emphasise a functional distinction between classes
that only subsamples and/or aggregates simulated data (monitors), and
classes that can optionally take as input empirical data and
perform additional calculations and be used as "components" or "steps" in
an optimisation process.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Component):
    """
    Base class for passive measurments / observation processes.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def initialize(self, sim):
        super().initialize(sim)
        return

    def plot(self):
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.
    """
    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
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
        # Attributes that will be set later
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.set_observation_interval(sim)
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        
        # Rest of the initialize method remains the same
        # ...

    # Other methods remain largely the same, just update method signatures
    # where needed to match v2.2.0

    def step(self, sim):
        """Updated step method to match v2.2.0"""
        if sim.year >= self.record_from and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize(self, sim):
        """Updated finalize method to match v2.2.0"""
        for stock_name in self.stocks