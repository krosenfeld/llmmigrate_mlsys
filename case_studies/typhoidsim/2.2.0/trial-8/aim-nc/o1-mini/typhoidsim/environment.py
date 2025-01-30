
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Mod):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        self.default_pars = ss.Pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day.
            volume=1,              # Volume of the environmental pool (e.g., ml).
            acceptable_level=600,  # CFU/ml threshold for interventions.
            transmission=ss.Pars(
                rel_trans=1e-3,     # Relative transmission rate from environment.
                shedding_rate=1.0,  # Rate of CFU shedding per infectious individual per day.
                env2ppl_exposure_rate=ss.Poisson(lam=2.0),  # Daily exposure rate from environment.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Initialize state variables
        self.sv = typ.StateVariables(self.name)

        # Buffer settings
        self.buffer_isteps = 2  # Number of timesteps to buffer CFU concentrations

    def init_results(self):
        npts = self.sim.npts
        self.add_result('cfu_conc', dtype=float, npts=npts, scale=False, label='Current CFU concentration')
        self.add_result('cfu_num', dtype=int, npts=npts, scale=False, label='Current number of CFUs')

    def init_pre(self, sim):
        """ Initialize with simulation information """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)

    def init_svs(self):
        """
        Initialize StateVariable objects
        """
        npts = self.sim.npts
        self.sv += typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)
        self.sv += typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)

    def init_env_pool(self, sim):
        """ Initialize the environmental CFU pool """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Initialize buffer history
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu      # Set initial CFU concentration

    def step(self):
        """ Update the environmental CFU concentration """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Convert to yearly rate if needed

        # Retrieve previous CFU concentration from buffer
        buffer_index = ti % self.buffer_isteps
        prev_cfu = self.sv.cfu_conc_buffer[buffer_index]

        # Update current CFU concentration with decay
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        
        # Optionally, incorporate shedding and other factors here
        # Example:
        # shed_cfu = self.calculate_shedding()
        # self.sv.cfu_conc[ti] += shed_cfu

    def update_results(self):
        """ Record the current state to results """
        current_ti = self.sim.ti
        previous_ti = current_ti - 1

        # Ensure we don't access negative indices
        if previous_ti >= 0:
            self.results['cfu_conc'][current_ti] = self.sv.cfu_conc[previous_ti]
            self.results['cfu_num'][current_ti] = int(self.sv.cfu_conc[previous_ti] * self.pars.volume)
        else:
            self.results['cfu_conc'][current_ti] = self.pars.init_cfu
            self.results['cfu_num'][current_ti] = int(self.pars.init_cfu * self.pars.volume)
