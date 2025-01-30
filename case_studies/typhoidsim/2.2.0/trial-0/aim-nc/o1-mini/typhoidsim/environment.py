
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
        self.parameters = sc.objdict(
            init_cfu=0,               # Initial level of CFUs in the environment.
            decay_rate=0.3,           # Decay rate of environmental CFUs per day
            volume=1,                 # Volume of the environmental pool (units defined in reference)
            acceptable_level=600,     # CFU/volume, typically CFU/ml (not used currently)
            transmission=ss.Pars(
                rel_trans=1e-3,                   # Long-cycle exposure multiplier
                shedding_rate=1.0,                # Rate of CFU shedding per infectious person per day
                env2ppl_exposure_rate=ss.Poisson(lam=2.0),  # Poisson rate for daily environmental exposures
            ),
        )
        self.update_parameters(pars, **kwargs)

        # State variables tracking
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of concentration buffer in timesteps

    def initialize(self, sim):
        """Initialize component with simulation parameters"""
        super().initialize(sim)
        self.init_results()
        self.init_svs()
        self.init_env_pool(sim)

    def init_results(self):
        npts = self.sim.npts
        self.results = sc.objdict({
            'cfu_conc': ss.Result(name=self.name, dtype=float, size=npts, label='Current CFU concentration'),
            'cfu_num': ss.Result(name=self.name, dtype=int, size=npts, label='Current number of CFUs'),
        })

    def init_svs(self):
        """Initialize StateVariable objects"""
        npts = self.sim.npts
        self.sv += typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)
        self.sv += typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)

    def init_env_pool(self, sim):
        """Initialize the environmental pool with initial CFU concentrations"""
        self.sv.cfu_conc_buffer[:] = self.parameters.init_cfu  # Fill history buffer
        self.sv.cfu_conc[sim.ti] = self.parameters.init_cfu      # Set initial concentration

    def advance(self):
        """Update environmental CFU concentration based on decay and shedding"""
        p = self.parameters
        sim = self.sim
        ti = sim.ti

        # Decay calculation
        effective_decay_rate = p.decay_rate * sim.time_step_days  # Adjust decay rate per timestep
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        new_cfu = prev_cfu * np.exp(-effective_decay_rate)
        self.sv.cfu_conc[ti] = new_cfu

        # TODO: Add shedding and other processes as needed

    def record(self):
        """Record current state to results"""
        current_cfu = self.sv.cfu_conc[self.sim.ti]
        self.results.cfu_conc[self.sim.ti] = current_cfu
        self.results.cfu_num[self.sim.ti] = int(current_cfu * self.parameters.volume)

    def reset(self):
        """Reset the component to initial state"""
        self.init_env_pool(self.sim)
        for result in self.results.values():
            result.reset()
        self.sv.reset()

