Below is an example refactoring that updates the code for starsim (ss) version 2.2.0, while preserving the overall structure, style, and functionality. The primary changes include using ss.ParamSet in place of ss.Pars and replacing ss.poisson(...) with ss.Poisson(...). If your specific 2.2.0 installation has additional or differing API changes, adjust accordingly.

--------------------------------------------------------------------------------
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Updated parameter definitions for v2.2.0
        self.default_pars(
            init_cfu=0,             # Initial level of CFUs in the environment
            decay_rate=0.3,         # Decay rate of environmental CFUs (per day)
            volume=1,               # Volume of the environmental pool
            acceptable_level=600,   # CFU/volume threshold (not currently used)
            # For v2.2.0, replace ss.Pars with ss.ParamSet
            transmission=ss.ParamSet(
                rel_trans=1e-3,
                shedding_rate=1.0,
                # Replace the older ss.poisson(lam=...) with ss.Poisson(...)
                env2ppl_exposure_rate=ss.Poisson(rate=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents
        self.sv = typ.StateVariables(self.name)

        # Used to buffer the concentration over time steps
        self.buffer_isteps = 2
        return

    def init_results(self):
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num',  npts, dtype=int,   scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """Initialize with sim information."""
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion
        return

    def init_svs(self):
        """
        Initialize StateVariable objects.
        """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc",         npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer",  self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def update(self):
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert daily decay rate to a yearly rate for consistency with sim.dt if needed
        effective_rate = p.decay_rate / tyd.day2year

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        # Save results from previous time step
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti]  = self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        return
--------------------------------------------------------------------------------

Notes on changes for v2.2.0:
• ss.Pars(...) is replaced with ss.ParamSet(...).  
• The Poisson distribution call is now ss.Poisson(rate=...), rather than ss.poisson(lam=...).  
• All other code logic, structure, and style remain the same, preserving original functionality.