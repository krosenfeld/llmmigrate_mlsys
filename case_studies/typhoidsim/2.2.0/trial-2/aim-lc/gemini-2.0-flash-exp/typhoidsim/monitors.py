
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
                 resampling_period=None, name=None, **kwargs):
        super().__init__(**kwargs)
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
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = None  # Number of age groups to record
        self.yearvec = None  # This monitor yearvec
        self.record = None
+        self.agg_func = None
         self.sample = None
-        self._apply = None
+        self.apply_func = None
         self.stock_ntpts = None
         self.stocks = ss.Results(self.name)
         return

    def init_pre(self, sim):
        super().init_pre(sim)
         self.set_observation_interval(sim)
         aggregation_functions = {
             "mean": np.mean,
@@ -24,11 +24,10 @@
             "max": np.max,
             "median": np.median,
             "sum": np.sum,
-            "subsample": None
         }
         if self.aggregate_time in set(aggregation_functions):
-            self.monitor_step = round(self.resampling_period/sim.dt)
+            self.monitor_step = round(self.resampling_period/sim.t.dt)
             self.monitor_period = self.resampling_period
-            self.agg_func = aggregation_functions.get(self.aggregate_time)
+            self.agg_func = aggregation_functions[self.aggregate_time]
         else:
             self.monitor_step = 1.0
             self.monitor_period = sim.t.dt
@@ -38,11 +37,11 @@
         self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)
 
         if self.aggregate_time is None or self.aggregate_time == "subsample":
-            self.sample = self._default_sampling
+            self.sample = self.default_sampling
             self.ntpts = len(self.yearvec)
             self.stock_ntpts = len(self.yearvec)
         else:
-            self.sample = self._aggregate_sampling
+            self.sample = self.aggregate_sampling
             self.ntpts = len(self.yearvec) # number of time points in the final result arrays
             self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.t.dt))  # number of time points for the internal stock arrays
 
@@ -83,10 +82,10 @@
         # Configure the monitor
         self.configure_recording_functions()
         return
-
+    
     def configure_recording_functions(self):
         # Select which function should be used
-        if self.aggregate_sex:
+        if self.aggregate_sex: # TODO: make this a state
             self.record = self._record_b
-            self._apply = self._apply_aggregated_sexes
+            self.apply_func = self._apply_aggregated_sexes
         else:
             self.record = self._record_fm
-            self._apply = self._apply_individual_sexes
+            self.apply_func = self._apply_individual_sexes
         return
 
     def set_observation_interval(self, sim):
@@ -120,7 +119,7 @@
         return
 
     def _apply_individual_sexes(self, sim):
-        ti = sim.ti
+        ti = self.ti
         living_folks = sim.people.alive
         living_males = sim.people.male & living_folks
         living_femal = sim.people.female & living_folks
@@ -130,8 +129,8 @@
             vals = tyu.get_attr_vals(sim, attrpath, attrname)
             if attrname.startswith("ti_"):
                 f_uids = ((vals == ti) & living_femal).uids
-                m_uids = ((vals == ti) & living_males).uids
-            else:
+                m_uids = ((vals == ti) & living_males).uids            
+            else: # TODO: simplify by using an .true() method, and remove this if/else
                 f_uids = (vals & living_femal).uids
                 m_uids = (vals & living_males).uids
             f_vals = self.scaling * \
@@ -144,7 +143,7 @@
         return
 
     def _apply_aggregated_sexes(self, sim):
-        ti = sim.ti
+        ti = self.ti
         living_folks = sim.people.alive
 
         for attrname, specs in sorted(self.to_record.items()):
@@ -159,23 +158,25 @@
             self.record(b_vals, stockname)
         return
 
-    def _default_sampling(self, sim):
-        if sim.ti % self.monitor_step == 0:
-            self._apply(sim)
+    def default_sampling(self, sim):
+        if self.ti % self.monitor_step == 0:
+            self.apply_func(sim)
             self.ti += 1
         return
 
-    def _aggregate_sampling(self, sim):
+    def aggregate_sampling(self, sim):
         # Stores everything, then aggregates at the end
-        self._apply(sim)
+        self.apply_func(sim)
         self.ti += 1
         return
 
     def aggregate(self, vals):
         if self.aggregate_time is None:
             return vals
+
         remainder = self.stock_ntpts % self.monitor_step
         reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
+
         if remainder != 0:
             downsampled_main = self.agg_func(reshaped_data, axis=1)
             if downsampled_main.shape[0] == self.ntpts:
@@ -186,8 +187,10 @@
             return self.agg_func(reshaped_data, axis=1)
 
     def apply(self, sim):
-        if sim.year >= self.record_from and (sim.year <= self.record_until):
+
+        if sim.t.now('year') >= self.record_from and (sim.t.now('year') <= self.record_until):
             self.sample(sim)
+
         return
 
     def finalize_results(self):
@@ -202,7 +205,7 @@
         dfs = []
         for res_name, res_value in self.results.items():
             if res_name == "yearvec":
-                break
+                continue
             for ab_idx in range(res_value.shape[1]):
                 data = {"label": res_name,
                         "x": res_value[:, ab_idx],
@@ -210,7 +213,7 @@
                         "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                         "age_bin_label": self.age_bin_labels[ab_idx],
                         "year": self.yearvec}
-                dfs.append(pd.DataFrame(data))
+                dfs.append(pd.DataFrame(data))           
         df = pd.concat(dfs, axis=0)
         return df
 
@@ -229,7 +232,7 @@
             plot_kw (dict): passed to ``plt.plot()``
         """
         # Configuration
-        flat = self.results.flatten()
+        flat = self.results.flatten(only_results=True)
         flat.pop('yearvec', None)
         n_cols = np.ceil(np.sqrt(len(flat)))  # Number of columns of axes
         default_figsize = np.array([8, 6])
@@ -287,7 +290,7 @@
         """
         from scipy.stats import gaussian_kde
 
-        # Configuration
+        # Configuration  # TODO: refactor to share code with self.plot()
         flat = self.results.flatten()
         flat.pop('yearvec')
 
@@ -321,7 +324,7 @@
                 # Loop through the selected time points and create kernel density estimates
                 for idx, ti in enumerate(t_indices):
                     data_ti = res[ti, :]
-                    try:
+                    if data_ti.sum() > 0:
                         resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100,
                                                      p=data_ti/data_ti.sum())
                         kde = gaussian_kde(resamples)
@@ -329,7 +332,7 @@
                         kde_data = kde_data / kde_data.max() + y_scaling * idx
                         data_ti = data_ti / data_ti.max()
                         ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data, color='#2f72de', alpha=0.3)
-                        ax.bar(self.age_bin_centers, data_ti, bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white")
+                        ax.bar(self.age_bin_centers, data_ti, bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white") # TODO: test that this works
                         ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                     except:
                         pass
@@ -364,7 +367,7 @@
     def apply(self, sim):
         """
         Checks states that should be mutually exlusive and collectively exhaustive
-        """
+        """       
         typ = sim.diseases.typhoid
 
         # Mutually exclusive estates
@@ -372,7 +375,7 @@
                       typ.subclinical & typ.chronic & typ.recovered
                       ).any()
         mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
-        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
+        mut_exc_3 = ~(typ.susceptible & typ.infected).any() # TODO: why is this not a state
         mut_exc_4 = ~(typ.unexposed & typ.infected).any()
 
         if not mut_exc_1:
@@ -405,7 +408,7 @@
         if not coll_exh:
             raise ValueError(
                 'Individual Boolean States should be collectively exhaustive but are not.')
-
+        
         checkall = np.array(
             [mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
         if not checkall.all():
