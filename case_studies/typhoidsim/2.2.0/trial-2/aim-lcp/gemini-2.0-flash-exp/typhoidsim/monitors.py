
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


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    Args:
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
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

    For instance in the Pakistan simulations with EMOD a value of 0.6 * 0.75 *
    reporting_rate (emod parameter) is used 60% blood culture sensitivity
    and 75% health care seeking. By default scaling=1.0, as if we had
    perfect sampling of the whole population.
    """
    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__(name=name)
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
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = None  # Number of age groups to record
        self.yearvec = None  # This monitor yearvec
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
+        self.stocks = ss.Results(self.name)
+        return
+
+    def init_pre(self, sim):
+        super().init_pre(sim)
         self.stock_ntpts = None
-        self.stocks = ss.Results(self.name)
-        return
-
-    def init_pre(self, sim):
-        super().init_pre(sim)
         self.set_observation_interval(sim)
         aggregation_functions = {
             "mean": np.mean,
@@ -172,12 +169,11 @@
         self.monitor_period = self.resampling_period
         self.agg_func = aggregation_functions.get(self.aggregate_time)
         else:
-            self.monitor_step = 1.0
+            self.monitor_step = 1 # TODO: maybe use self.t.dt
             self.monitor_period = sim.dt
 
         # Output year vector
-        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)
-
+        self.yearvec = np.arange(self.record_from, self.record_until+self.monitor_period, self.monitor_period)
         if self.aggregate_time is None or self.aggregate_time == "subsample":
             self.sample = self._default_sampling
             self.ntpts = len(self.yearvec)
@@ -186,7 +182,7 @@
         else:
             self.sample = self._aggregate_sampling
             self.ntpts = len(self.yearvec) # number of time points in the final result arrays
-            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # number of time points for the internal stock arrays
+            self.stock_ntpts = len(np.arange(self.record_from, self.record_until+sim.dt, sim.dt))  # number of time points for the internal stock arrays
 
         self.nags = len(self.age_bins) - 1  # Number of age groups
 
@@ -233,9 +229,10 @@
                 for sex in sexes:
                     self.stocks += [ss.Result(f"{sex}_{attrlbl}",
                                                (self.stock_ntpts, self.nags), dtype=res_dtype,
-                                               scale=False, label=f"{sex}_{reslbl}"),]
+                                               scale=False, label=f"{sex}_{reslbl}", module=self.name), ]
 
                     self.results += [
+
                         ss.Result(f"{sex}_{attrlbl}",
                                   (self.ntpts, self.nags), dtype=res_dtype,
                                   scale=True, label=f"{sex}_{reslbl}", module=self.name), ]
@@ -279,7 +276,7 @@
     def _record_fm(self, f_vals, m_vals, stock_name):
         self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
         self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
-        return
+        return None
 
     def _record_b(self, b_vals, stock_name):
         self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
@@ -304,7 +301,7 @@
                      np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]
 
             stockname = self.attrname_to_stockname[attrname]
-            self.record(f_vals, m_vals, stockname)
+            self.record(f_vals, m_vals, stockname) # TODO: add time index
         return
 
     def _apply_aggregated_sexes(self, sim):
@@ -320,7 +317,7 @@
             b_vals = self.scaling * \
                      np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
             stockname = self.attrname_to_stockname[attrname]
-            self.record(b_vals, stockname)
+            self.record(b_vals, stockname) # TODO: add time index
         return
 
     def _default_sampling(self, sim):
@@ -338,11 +335,13 @@
         return

     def aggregate(self, vals):
+        """ Aggregate the results from the raw time step to a coarser one """
         if self.aggregate_time is None:
             return vals
         remainder = self.stock_ntpts % self.monitor_step
         reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
         if remainder != 0:
+            # Handle the case where the end is not a multiple of the interval
             downsampled_main = self.agg_func(reshaped_data, axis=1)
             if downsampled_main.shape[0] == self.ntpts:
                 return downsampled_main
@@ -352,14 +351,14 @@
             return self.agg_func(reshaped_data, axis=1)
 
     def apply(self, sim):
-        if sim.year >= self.record_from and (sim.year <= self.record_until):
+        if sim.t.now('year') >= self.record_from and (sim.t.now('year') <= self.record_until):
             self.sample(sim)
         return
 
-    def finalize_results(self):
+    def finalize(self):
         for stock_name in self.stocks:
             self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:]) if self.agg_func is not None else self.stocks[stock_name][:]
         self.results["yearvec"][:] = self.yearvec
-        super().finalize_results()
+        super().finalize()
         return
 
     def to_df(self):
@@ -455,7 +454,7 @@
                 ax.set_xlabel('Age (years)')
                 ax.legend()
 
-        sc.figlayout(fig=fig)
+        ss.figlayout(fig=fig)
         return fig
 
     def plot_waterfall(self, key=None, max_timepoints=16,  fig=None, style='fancy', fig_kw=None, plot_kw=None):
@@ -548,7 +547,7 @@
                 ax.set_ylabel('Year')
                 title = getattr(res, 'label', key)
                 ax.set_title(title)
-#                ax.legend()
+        #        ax.legend()
         sc.figlayout(fig=fig)
         return fig
 
@@ -609,4 +608,3 @@
         if not checkall.all():
             self.success = False
         return
-
