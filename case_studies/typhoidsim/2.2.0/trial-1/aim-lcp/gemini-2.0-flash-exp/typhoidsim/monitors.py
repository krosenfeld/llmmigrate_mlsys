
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
    Base class for passive measurments / observation processes.

    Args:
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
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
+        self.agg_func = None
         self.sample = None
-        self._apply = None
         self.stock_ntpts = None
         self.stocks = ss.Results(self.name)
         return

    def init_pre(self, sim):
        super().init_pre(sim)
-        self.set_observation_interval(sim)
+        self.set_observation_interval()
+
         aggregation_functions = {
             "mean": np.mean,
             "min": np.min,
@@ -14,15 +14,16 @@
             "median": np.median,
             "sum": np.sum,
             "subsample": None
-        }
+        }       
         if self.aggregate_time in set(aggregation_functions):
-            self.monitor_step = round(self.resampling_period/sim.dt)
+            self.monitor_step = round(self.resampling_period/sim.t.dt)
             self.monitor_period = self.resampling_period
             self.agg_func = aggregation_functions.get(self.aggregate_time)
         else:
             self.monitor_step = 1.0
-            self.monitor_period = sim.dt
-
+            self.monitor_period = sim.t.dt
+
+
         # Output year vector
         self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)
 
@@ -33,7 +34,7 @@
             self.stock_ntpts = len(self.yearvec)
         else:
             self.sample = self._aggregate_sampling
-            self.ntpts = len(self.yearvec) # number of time points in the final result arrays
+            self.ntpts = len(self.yearvec)  # number of time points in the final result arrays
             self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # number of time points for the internal stock arrays
 
         self.nags = len(self.age_bins) - 1  # Number of age groups
@@ -44,10 +45,11 @@
         # Save a mapping between human readable age bin label and column index in the results array
         self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
         self.age_bin_centers = (self.age_bins[0:-1] + self.age_bins[1:])/2.0
-
+        
         if self.to_record is None:
             states_of_interest = ["ti_infected", "infected",
                                   "ti_prepatent", "prepatent",
+
                                   "ti_acute", "acute", "ti_subclinical", "subclinical",
                                   "ti_chronic", "chronic",
                                   "ti_recovered", "recovered"]
@@ -77,12 +79,12 @@
                 for sex in sexes:
                     self.stocks += [ss.Result(self.name, f"{sex}_{attrlbl}",
                                                (self.stock_ntpts, self.nags), dtype=res_dtype,
-                                               scale=False, label=f"{sex}_{reslbl}"),]
+                                               scale=False, label=f"{sex}_{reslbl}") ]
 
                     self.results += [
                         ss.Result(self.name, f"{sex}_{attrlbl}",
                                   (self.ntpts, self.nags), dtype=res_dtype,
-                                  scale=True, label=f"{sex}_{reslbl}"), ]
+                                  scale=True, label=f"{sex}_{reslbl}") ]
 
         self.results += [ss.Result(self.name, f"yearvec", (self.ntpts, ),
                                    dtype=float, scale=False, label=f"Calendar years (float representation)"), ]
@@ -95,7 +97,7 @@
         # Select which function should be used
         if self.aggregate_sex:
             self.record = self._record_b
-            self._apply = self._apply_aggregated_sexes
+            self.apply_method = self._apply_aggregated_sexes
         else:
             self.record = self._record_fm
             self._apply = self._apply_individual_sexes
@@ -103,15 +105,15 @@
 
     def set_observation_interval(self):
         """ Set the correction endpoints of the observation period recorded by this monitor"""
-        if self.record_from is None and self.record_until is None:
-            start_year = sim.pars.start
-            stop_year = sim.pars.end
-        elif self.record_from is not None and self.record_until is None:
-            start_year = self.record_from if not self.record_from < sim.pars.start else sim.pars.start
-            stop_year = sim.pars.end
-        elif self.record_from is None and self.record_until is not None:
-            start_year = sim.pars.start
-            stop_year = self.record_until if not self.record_until > sim.pars.end else sim.pars.end
+        if self.record_from is None and self.record_until is None: # Default: entire sim
+            start_year = self.sim.pars.start
+            stop_year = self.sim.pars.stop
+        elif self.record_from is not None and self.record_until is None: # Default: from specified point to end
+            start_year = self.record_from if not self.record_from < self.sim.pars.start else self.sim.pars.start
+            stop_year = self.sim.pars.stop
+        elif self.record_from is None and self.record_until is not None: # Default: from sim start to specified point
+            start_year = self.sim.pars.start
+            stop_year = self.record_until if not self.record_until > self.sim.pars.stop else self.sim.pars.stop
         else:
             start_year = self.record_from
             stop_year = self.record_until
@@ -131,11 +133,11 @@
         return
 
     def _apply_individual_sexes(self, sim):
-        ti = sim.ti
+        ti = self.ti
         living_folks = sim.people.alive
         living_males = sim.people.male & living_folks
         living_femal = sim.people.female & living_folks
-
+        
         for attrname, specs in sorted(self.to_record.items()):
             attrpath = specs["path"]
             vals = tyu.get_attr_vals(sim, attrpath, attrname)
@@ -156,7 +158,7 @@
         return
 
     def _apply_aggregated_sexes(self, sim):
-        ti = sim.ti
+        ti = self.ti
         living_folks = sim.people.alive
 
         for attrname, specs in sorted(self.to_record.items()):
@@ -169,13 +171,13 @@
             b_vals = self.scaling * \
                      np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
             stockname = self.attrname_to_stockname[attrname]
-            self.record(b_vals, stockname)
+            self.record(b_vals, stockname)       
         return
 
     def _default_sampling(self, sim):
-        if sim.ti % self.monitor_step == 0:
-            self._apply(sim)
-            self.ti += 1
+        if self.ti % self.monitor_step == 0:
+            self.apply_method(sim)
+            self.ti += 1        
         return
 
     def _aggregate_sampling(self, sim):
@@ -187,7 +189,7 @@
     def aggregate(self, vals):
         if self.aggregate_time is None:
             return vals
-        remainder = self.stock_ntpts % self.monitor_step
+        remainder = self.stock_ntpts % int(self.monitor_step)
         reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
         if remainder != 0:
             downsampled_main = self.agg_func(reshaped_data, axis=1)
@@ -199,8 +201,9 @@
             return self.agg_func(reshaped_data, axis=1)
 
     def apply(self, sim):
-        if sim.year >= self.record_from and (sim.year <= self.record_until):
+        self.ti = sim.t.ti
+        if sim.t.now('year') >= self.record_from and (sim.t.now('year') <= self.record_until):
             self.sample(sim)
+
         return
 
     def finalize_results(self):
@@ -208,7 +211,7 @@
             self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:]) if self.agg_func is not None else self.stocks[stock_name][:]
         self.results["yearvec"][:] = self.yearvec
         super().finalize_results()
-        return
+        return        
 
     def to_df(self):
         """ Transform results to a pandas dataframe """
@@ -221,7 +224,7 @@
                         "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                         "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                         "age_bin_label": self.age_bin_labels[ab_idx],
-                        "year": self.yearvec}
+                        "year": self.yearvec}        
                 dfs.append(pd.DataFrame(data))
         df = pd.concat(dfs, axis=0)
         return df
@@ -230,7 +233,7 @@
         """
         Plot all results in the Sim object after the simulation has run
 
-        Args:
+        Args:            
             key (str): the results key to plot (by default, all)
             t_index (int): the time index in the monitor's yearvec vector
             fig (Figure): if provided, plot results into an existing figure
@@ -247,7 +250,7 @@
         figsize = default_figsize * figsize_factor
         fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
         plot_kw = sc.mergedicts({'lw': 2}, plot_kw)
-
+    
         # Time vector
         yearvec = self.yearvec
 
@@ -270,7 +273,7 @@
             for ax, (key, res) in zip(axs, flat.items()):
                 for tidx in sorted(t_index):
                     ax.bar(np.arange(0, len(self.age_bin_centers)), res[tidx, :], **plot_kw, label=f"t={yearvec[tidx]:.4f}", alpha=0.2)
-                    ax.set_xticks(np.arange(0, len(self.age_bin_centers)), self.age_bin_labels)
+                    ax.set_xticks(np.arange(0, len(self.age_bin_centers)), self.age_bin_labels)          
 
                 title = getattr(res, 'label', key)
                 ax.set_title(title)
@@ -350,4 +353,3 @@
         if not checkall.all():
             self.success = False
         return
-
