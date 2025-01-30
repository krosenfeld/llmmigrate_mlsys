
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
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = None  # Number of age groups to record
        self.yearvec = None  # This monitor yearvec
        self.record = None
+        self.agg_func = None
         self.sample = None
         self._apply = None
         self.stock_ntpts = None
         self.stocks = ss.Results(self.name)
         return

     def init_pre(self, sim):
         super().init_pre(sim)
-        self.set_observation_interval(sim)
+        self.set_observation_interval()
         aggregation_functions = {
             "mean": np.mean,
             "min": np.min,
@@ -41,7 +40,7 @@
             "subsample": None
         }
         if self.aggregate_time in set(aggregation_functions):
-            self.monitor_step = round(self.resampling_period/sim.dt)
+            self.monitor_step = round(self.resampling_period/self.t.dt)
             self.monitor_period = self.resampling_period
             self.agg_func = aggregation_functions.get(self.aggregate_time)
         else:
@@ -50,7 +49,7 @@
             self.agg_func = None
 
         # Output year vector
-        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)
+        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period) # TODO: make time aware
 
         if self.aggregate_time is None or self.aggregate_time == "subsample":
             self.sample = self._default_sampling
@@ -58,7 +57,7 @@
             self.stock_ntpts = len(self.yearvec)
         else:
             self.sample = self._aggregate_sampling
-            self.ntpts = len(self.yearvec) # number of time points in the final result arrays
-            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # number of time points for the internal stock arrays
+            self.ntpts = len(self.yearvec) # Number of time points in the final result arrays
+            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, self.t.dt))  # number of time points for the internal stock arrays
 
         self.nags = len(self.age_bins) - 1  # Number of age groups

@@ -84,10 +83,10 @@
                 if attrname.startswith("ti"):
                     attrlbl = attrname.replace("ti", "new")
                 else:
-                    attrlbl = f"n_{attrname}"
+                    attrlbl = f'n_{attrname}'
 
                 reslbl = specs["label"] if "label" in specs else attrlbl
-                self.attrname_to_stockname[attrname] = attrlbl
+                self.attrname_to_stockname[attrname] = attrlbl # Store for later use
 
                 if self.aggregate_sex:
                     sexes = ["b"]   # aggregate both sexes
@@ -101,7 +100,7 @@
                     self.results += [
                         ss.Result(self.name, f"{sex}_{attrlbl}",
                                   (self.ntpts, self.nags), dtype=res_dtype,
-                                  scale=True, label=f"{sex}_{reslbl}"), ]
+                                  scale=True, label=f'{sex}_{reslbl}'), ]
 
         self.results += [ss.Result(self.name, f"yearvec", (self.ntpts, ),
                                    dtype=float, scale=False, label=f"Calendar years (float representation)"), ]
@@ -121,14 +120,14 @@
             self._apply = self._apply_individual_sexes
         else:
             self.record = self._record_fm
-            self._apply = self._apply_individual_sexes
+            self._apply = self._apply_individual_sexes # TODO: is this right?
         return
 
-    def set_observation_interval(self, sim):
+    def set_observation_interval(self):
         """ Set the correction endpoints of the observation period recorded by this monitor"""
         if self.record_from is None and self.record_until is None:
-            start_year = sim.pars.start
-            stop_year = sim.pars.end
+            start_year = self.t.start
+            stop_year = self.t.stop
         elif self.record_from is not None and self.record_until is None:
             start_year = self.record_from if not self.record_from < sim.pars.start else sim.pars.start
             stop_year = sim.pars.end
@@ -186,7 +185,7 @@
         return
 
     def _default_sampling(self, sim):
-        if sim.ti % self.monitor_step == 0:
+        if self.ti % self.monitor_step == 0: # TODO: correct ti
             self._apply(sim)
             self.ti += 1
         return
@@ -208,7 +207,7 @@
             return np.vstack([downsampled_main, downsampled_remainder[None, :]])
         else:
             return self.agg_func(reshaped_data, axis=1)
-
+    
     def apply(self, sim):
         if sim.year >= self.record_from and (sim.year <= self.record_until):
             self.sample(sim)
@@ -226,15 +225,15 @@
         for res_name, res_value in self.results.items():
             if res_name == "yearvec":
                 break
-            for ab_idx in range(res_value.shape[1]):
+            for ab_idx in range(res_value.shape[1]): # TODO: make more flexible
                 data = {"label": res_name,
                         "x": res_value[:, ab_idx],
                         "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                         "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                         "age_bin_label": self.age_bin_labels[ab_idx],
-                        "year": self.yearvec}
+                        "year": self.yearvec} # TODO: make time aware
                 dfs.append(pd.DataFrame(data))
-        df = pd.concat(dfs, axis=0)
+        df = pd.concat(dfs, axis=0) # TODO: fix
         return df
 
     def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
@@ -249,8 +248,7 @@
             plot_kw (dict): passed to ``plt.plot()``
         """
         # Configuration
-        flat = self.results.flatten()
-        flat.pop('yearvec')
+        flat = self.results.flatten(only_results=True)
         n_cols = np.ceil(np.sqrt(len(flat)))  # Number of columns of axes
         default_figsize = np.array([8, 6])
         figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1,
@@ -261,7 +259,7 @@
         plot_kw = sc.mergedicts({'lw': 2}, plot_kw)
 
         # Time vector
-        yearvec = self.yearvec
+        yearvec = self.yearvec # TODO: make time aware
 
         if t_index is None:
             t_index = np.random.choice(len(yearvec)-2, 5, replace=False)  # Pick five time points to plot
@@ -270,8 +268,7 @@
         # Do the plotting
         with sc.options.with_style(style):
             if key is not None:
-                flat = {k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"}
-
+                flat = {k: v for k, v in flat.items() if k.startswith(key)}
             # Get the figure
             if fig is None:
                 fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
@@ -343,8 +340,7 @@
         """
         from scipy.stats import gaussian_kde
 
-        # Configuration
-        flat = self.results.flatten()
+        flat = self.results.flatten(only_results=True)
         flat.pop('yearvec')
 
         n_cols = np.ceil(np.sqrt(len(flat)))  # Number of columns of axes
@@ -364,8 +360,7 @@
         # Do the plotting
         with sc.options.with_style(style):
             if key is not None:
-                flat = {k: v for k, v in flat.items() if
-                        k.startswith(key) and k.name != "yearvec"}
+                flat = {k: v for k, v in flat.items() if k.startswith(key)}
 
             # Get the figure
             if fig is None:
@@ -433,7 +428,7 @@
         return
 
     def update_results(self, sim):
-        return self.apply(sim)
+        return self.step(sim) # TODO: is this correct?
 
     def apply(self, sim):
         """
@@ -477,5 +472,4 @@
         if not checkall.all():
             self.success = False
         return
-
+