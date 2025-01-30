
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
        self.default_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day (init_cfu * exp(-decay_rate * t))
            volume=1,              # Assumed volume of the environmental pool. Units: to be defined.
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment)
                                     # TODO: to be used with an environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure multiplier, targeted by interventions
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.Distributions.poisson(lam=2.0)  # Poisson distribution for daily exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables that do not track individual agents
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps

    def initialize(self, sim):
        """ Initialize with simulation information """
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t-1

    def init_svs(self):
        """
        Initialize StateVariable objects
        """
        npts = self.sim.npts

        self.sv.add_variable(typ.StateVariable(self.name, "cfu_conc", npts, dtype=float))
        self.sv.add_variable(typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float))

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu       # Fill initial conditions

    def update(self):
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = change_rate  # Assuming starsim v2.2.0 uses consistent time units

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        # TODO: Add shedded CFUs and other factors if applicable

    def update_results(self):
        current_time = self.sim.ti
        previous_time = current_time - 1 if current_time > 0 else 0
        self.results['cfu_conc'][current_time] = self.sv.cfu_conc[previous_time]
        self.results['cfu_num'][current_time] = int(self.sv.cfu_conc[previous_time] * self.pars.volume)

    def setup_results(self):
        """ Define results to be recorded """
        npts = self.sim.npts
        self.results.add_result('cfu_conc', shape=npts, dtype=float, scale=False, label='Current CFU concentration')
        self.results.add_result('cfu_num', shape=npts, dtype=int, scale=False, label='Current number of CFUs')
