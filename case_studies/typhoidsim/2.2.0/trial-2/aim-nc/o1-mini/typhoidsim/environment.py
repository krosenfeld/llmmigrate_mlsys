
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
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        
        # Define default parameters
        self.default_pars = sc.objdict(
            init_cfu=0,              # Initial level of CFUs in the environment.
            decay_rate=0.3,          # Decay rate of environmental CFUs per day.
            volume=1,                # Assumed volume of the environmental pool.
            acceptable_level=600,    # CFU/volume, usually expressed in CFU/ml.
            transmission=ss.Pars(
                rel_trans=1e-3,                     # Long-cycle exposure multiplier.
                shedding_rate=1.0,                  # Rate at which infectious people shed CFUs.
                env2ppl_exposure_rate=ss.Poisson(lam=2.0)  # Poisson rate for daily exposures.
            ),
            buffer_isteps=2          # Length of the concentration buffer in timesteps.
        )
        
        # Update parameters with any user-supplied values
        self.set_pars(pars, **kwargs)
        
        # Initialize state variables
        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = self.pars.buffer_isteps

    def initialize(self, sim):
        """Initialize the component with simulation information."""
        super().initialize(sim)
        self.init_svs(sim)
        self.init_env_pool(sim)
        self.init_results(sim)

    def init_svs(self, sim):
        """
        Initialize StateVariable objects.
        """
        npts = sim.npts

        self.sv.add(typ.StateVariable(self.name, "cfu_conc", npts, dtype=float))
        self.sv.add(typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float))

    def init_env_pool(self, sim):
        """Initialize the environmental pool with initial CFU concentrations."""
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the buffer history
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu       # Set initial concentration

    def init_results(self, sim):
        """Initialize result storage."""
        npts = sim.npts
        self.results = sc.objdict(
            cfu_conc=ss.Result(name=self.name, var='cfu_conc', size=npts, dtype=float, scale=False, label='Current CFU concentration'),
            cfu_num=ss.Result(name=self.name, var='cfu_num', size=npts, dtype=int, scale=False, label='Current number of CFUs')
        )

    def update(self):
        """Update the environmental CFU concentrations."""
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate (convert to per timestep)
        effective_rate = (p.decay_rate / tyd.day2year) * sim.dt  # Assuming tyd.day2year converts days to years

        # Retrieve previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply decay to the previous CFU concentration
        new_cfu = prev_cfu * np.exp(-effective_rate)
        self.sv.cfu_conc[ti] = new_cfu

        # Update the buffer with the new CFU concentration
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu

    def update_results(self):
        """Store the current state variables into results."""
        ti = self.sim.ti
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti]
        self.results.cfu_num[ti] = int(self.sv.cfu_conc[ti] * self.pars.volume)
