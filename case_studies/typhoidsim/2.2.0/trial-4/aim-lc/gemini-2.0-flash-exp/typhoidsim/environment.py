
"""
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc
import numba as nb

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A module to simulate an environmental pool of a pathogen, e.g. in water or food.

    Args:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of environmental in fraction of CFUs that decay in 1/day
            (init_cfu*exp(-decay_rate*t))
        volume (float): Assumed volume of the environmental pool. Units: to be defined
            (see https://www.pnas.org/doi/full/10.1073/pnas.1719579115)
        acceptable_level (float): CFU/volume, usually expressed in CFU/ml (not used at the moment)
        rel_trans (float): Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
        shedding_rate (float): Rate at which infectious people shed colony-forming units to the environment (per day)
        env2ppl_exposure_rate (Dist): Poisson rate determining the daily amount of exposures for environment route
            (num exposures * volume)/day -- lam is equivalent to typhoid_environmental_exposure_rate
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental in fraction of CFUs that decay in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,            # Assumed volume of the environmental pool. Units: to be defined: See https://www.pnas.org/doi/full/10.1073/pnas.1719579115
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
            shedding_rate=1.0,                           # Rate at which infectious people shed colony-forming units to the environment (per day)
            env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate determining the daily amount of exposures for environment route (num exposures * volume)/day -- lam is equivalent to typhoid_environmental_exposure_rate
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents, ~and it's not a Result
        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
+        """ Initialize results """
         super().init_results()
-        npts = self.sim.npts
-        self.results += [
-            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
-            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
+        self.define_results(
+            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
+            ss.Result('cfu_num',  dtype=int,   scale=False, label='Current number of CFUs'),
         ]
         return

     def init_pre(self, sim):
-        """ Initialize with sim information """
+        """ Initialize with sim information, StateVariables, and the environmental pool """
         super().init_pre(sim)
         self.init_svs()
-        self.init_env_pool(sim)  # Initialise the environmental pool of contagion at t-1
+        self.init_env_pool()  # Initialise the environmental pool of contagion at t-1
         return

     def init_svs(self):
         """
-        Initialise StateVariable objects
+        Initialise StateVariable objects (non-agent-based)
         """
-        npts = self.sim.npts
-
-        self.sv += [typ.StateVariable(self.name, "cfu_conc",    npts, dtype=float),]
-        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer",   self.buffer_isteps, dtype=float),]
+        npts = self.t.npts
+        self.sv += [
+            typ.StateVariable(self.name, "cfu_conc",    npts, dtype=ss.dtypes.float),
+            typ.StateVariable(self.name, "cfu_conc_buffer",   self.buffer_isteps, dtype=ss.dtypes.float),
+        ]
         return

-    def init_env_pool(self, sim):
+    def init_env_pool(self):
+        """ Initialize the environmental pool """
         self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
-        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu     # Fill initial conditions
+        self.sv.cfu_conc[self.ti] = self.pars.init_cfu     # Fill initial conditions
         return

-    def update(self):
-        sim = self.sim
-        ti = self.sim.ti
+    def step(self):
+        """ Calculate the new concentration of CFUs in the environment """
+
+        # Get parameters
+        ti = self.ti
         p = self.pars
+
         # For external changes that may promote bacterial growth
         change_rate = p.decay_rate
         effective_rate = (change_rate / tyd.day2year)  # transform to yearly rate
+        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
 
-        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
-        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*sim.dt)  # + shedded into environment + decay
+        # Calculate new values
+        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*self.t.dt)  # + shedded into environment + decay
         return

     def update_results(self):
-        self.results['cfu_conc'][self.sim.ti]  = self.sv.cfu_conc[self.sim.ti-1]
-        self.results['cfu_num'][self.sim.ti]   = self.sv.cfu_conc[self.sim.ti-1] * self.pars.volume
+        """ Store results """
+        self.results.cfu_conc[self.ti]  = self.sv.cfu_conc[self.ti-1]
+        self.results.cfu_num[self.ti]   = self.sv.cfu_conc[self.ti-1] * self.pars.volume
         return
+
+    @property
+    def cfu_conc(self):
+        """ Return the current CFU concentration from the StateVariables """
+        return self.sv.cfu_conc[self.ti]
+
+    def get_env_exposure_rate(self, uids):
+        """
+        Helper function for calculating exposure via the environmental pathway.
+
+        Args:
+            uids: indices of people for whom to calculate the exposure.
+
+        Returns:
+            An array of environmental exposure rates
+        """
+        env_rate = self.pars.env2ppl_exposure_rate.rvs(uids)
+        return env_rate * self.cfu_conc * self.pars.volume * self.pars.rel_trans
+
+    def shed_from_agents(self, uids, shedding_rate=None):
+        """
+        Take the infectious agents and increase the environmental CFU concentration
+        """
+        if shedding_rate is None:
+            shedding_rate = self.pars.shedding_rate
+        shed = len(uids) * shedding_rate
+        self.sv.cfu_conc_buffer[self.ti % self.buffer_isteps] += shed # Add to the buffer
+        return
+
+
+@nb.njit
+def _compute_env_exposure(env_rate, rvs):
+    """ Compute the probability of environmental exposure"""
+    p_env = 1 - np.exp(-env_rate)
+    env_exposed = p_env > rvs
+    return env_exposed
