"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):  # Changed from Demographics to Component
    def __init__(self, name='env_pool', pars=None, **kwargs):  # Added name parameter
        super().__init__(name=name)  # Pass name to super().__init__
        self.init_pars(  # Changed from default_pars to init_pars
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental in fraction of CFUs that decay in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,            # Assumed volume of the environmental pool. Units: to be defined
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment)
            transmission=dict(  # Changed from ss.Pars to dict
                rel_trans=1e-3,     # Long-cycle exposure multiplier
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate for daily exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track variables that don't track individual agent states
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        npts = self.sim.npts
        self.results.update({  # Changed from += to update()
            'cfu_conc': ss.Result(npts, dtype=float, scale=False, label='Current CFU concentration'),
            'cfu_num': ss.Result(npts, dtype=int, scale=False, label='Current number of CFUs'),
        })
        return

    def initialize(self, sim):  # Changed from init_pre to initialize
        """ Initialize with sim information """
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialise the environmental pool of contagion at t-1
        return

    def init_svs(self):
        """
        Initialise StateVariable objects
        """
        npts = self.sim.npts

        self.sv.add([  # Changed from += to add()
            typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ])
        return

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
        self.sv.cfu_conc[sim.t_idx] = self.pars.init_cfu  # Changed from ti to t_idx
        return

    def step(self):  # Changed from update to step
        t_idx = self.sim.t_idx  # Changed from ti to t_idx
        p = self.pars
        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # transform to yearly rate

        prev_cfu = self.sv.cfu_conc_buffer[t_idx % self.buffer_isteps]
        self.sv.cfu_conc[t_idx] = prev_cfu * np.exp(-effective_rate*self.sim.dt)
        return

    def update_results(self):
        t_idx = self.sim.t_idx  # Change