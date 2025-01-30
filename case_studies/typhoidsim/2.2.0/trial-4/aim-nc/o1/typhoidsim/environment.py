import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool component. In starsim 2.x, ss.Component
        is a more general base class than ss.Demographics in earlier versions.
        """
        super().__init__()
        
        # Define default parameters using the updated starsim 2.x API
        self.default_pars(
            init_cfu=0,            # Initial CFU level in the environment
            decay_rate=0.3,        # Daily exponential decay rate
            volume=1,              # Volume of the environmental pool
            acceptable_level=600,  # Unused placeholder for "safe" CFU level
            transmission=ss.Parameters(  # Updated from ss.Pars to ss.Parameters
                rel_trans=1e-3,    
                shedding_rate=1.0,
                # Updated from ss.poisson(lam=...) to ss.rvs.poisson(...)
                env2ppl_exposure_rate=ss.rvs.poisson(2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # StateVariables for tracking environment-level CFU concentration
        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = 2
        return

    def init_results(self):
        """
        Create results objects so we can record data over time.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num',  npts, dtype=int,   scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """
        Called before the simulation loop starts.
        In starsim 2.x, call super().initialize(sim) instead of super().init_pre(sim).
        """
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """
        Create our StateVariable objects.
        """
        npts = self.sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,              dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self, sim):
        """
        Set initial CFU concentration in the environment.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def update(self):
        """
        Update environmental CFU concentration each timestep, applying decay.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert daily decay rate to a per-year rate, then apply dt
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        """
        Write the latest CFU data into the results arrays.
        """
        # Record data from the previous timestep (ti-1)
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti]  = (
            self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        )
        return