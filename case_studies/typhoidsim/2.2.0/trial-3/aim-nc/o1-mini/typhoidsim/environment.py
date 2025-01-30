
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    def __init__(self, sim, pars=None, metadata=None, **kwargs):
        super().__init__(sim, pars=pars, metadata=metadata, **kwargs)
        self.default_pars = ss.Pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day.
            volume=1,              # Volume of the environmental pool. Units defined in relevant literature.
            acceptable_level=600,  # CFU/ml, used with environmental monitor interventions.
            transmission=ss.Pars(
                rel_trans=1e-3,                              # Long-cycle exposure multiplier.
                shedding_rate=1.0,                           # Rate at which infectious individuals shed CFUs into the environment per day.
                env2ppl_exposure_rate=ss.Distribution.poisson(lam=2.0),  # Poisson-distributed daily exposures.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in timesteps

    def init_results(self):
        npts = self.sim.npts
        self.results = {
            'cfu_conc': ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            'cfu_num': ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        }

    def init_pre(self):
        """Initialize with simulation information"""
        self.init_svs()
        self.init_env_pool()
    
    def init_svs(self):
        """
        Initialize StateVariable objects
        """
        npts = self.sim.npts

        self.sv += typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)
        self.sv += typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)

    def init_env_pool(self):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
        self.sv.cfu_conc[self.sim.ti] = self.pars.init_cfu     # Set initial conditions

    def step(self):
        p = self.pars
        sim = self.sim
        ti = sim.ti

        # Calculate effective decay rate
        decay_rate_yearly = p.decay_rate / tyd.day2year  # Convert to yearly rate

        # Retrieve previous CFU concentration
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Update CFU concentration with decay
        new_cfu = prev_cfu * np.exp(-decay_rate_yearly * sim.dt)

        # Assign the updated concentration
        self.sv.cfu_conc[ti] = new_cfu

        # Update buffer
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu

    def collect_results(self):
        current_cfu = self.sv.cfu_conc[self.sim.ti]
        self.results['cfu_conc'][self.sim.ti] = current_cfu
        self.results['cfu_num'][self.sim.ti] = int(current_cfu * self.pars.volume)
