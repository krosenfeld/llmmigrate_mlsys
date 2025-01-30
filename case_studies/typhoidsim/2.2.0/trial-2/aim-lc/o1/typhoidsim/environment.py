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
    """
    A module representing an environmental reservoir of infection (e.g. a water source).
    It tracks the concentration of CFUs (colony-forming units) and how they change over time.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the environmental module with parameters.

        Args:
            pars (dict): optional dictionary of parameters for this module
            metadata (dict): metadata (currently unused)
            kwargs (dict): additional parameters for overriding defaults
        """
        super().__init__()
        self.define_pars(
            init_cfu=0,           # Initial level of CFUs in the environment
            decay_rate=0.3,       # Decay rate in 1/day -> CFUs decay according to init_cfu*exp(-decay_rate*t)
            volume=1,             # Volume of the environmental pool
            acceptable_level=600, # CFU threshold (not currently used)
            transmission=ss.Pars(
                rel_trans=1e-3,                              # Exposure multiplier for environment route
                shedding_rate=1.0,                           # Rate at which infectious people shed CFUs per day
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Number of daily exposures leading to infection from environment
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track continuous state variables here (not agent-based states)
        self.sv = typ.StateVariables(self.name)

        # Define how far back in time to store concentration; used for time-lag calculations if needed
        self.buffer_isteps = 2
        return


    def init_results(self):
        """
        Initialize results for saving environmental CFU data.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result('cfu_conc', shape=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=npts, dtype=int,   scale=False, label='Current number of CFUs'),
        ]
        return


    def init_pre(self, sim):
        """
        Called before the simulation starts.
        Sets up storage arrays and initial conditions.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return


    def init_svs(self):
        """
        Initialize the state variables used for internal tracking of the pool.
        """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return


    def init_env_pool(self, sim):
        """
        Set the initial conditions for the environmental reservoir.
        """
        # Fill buffer history and the current sim time with the initial CFU value
        self.sv.cfu_conc_buffer[:]   = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]     = self.pars.init_cfu
        return


    def step(self):
        """
        Update the state of the environmental reservoir each timestep.
        """
        sim = self.sim
        ti  = sim.ti
        p   = self.pars

        # Convert daily decay rate to the simulation's time unit. Defaults to year in starsim.
        rate_conversion = tyd.day2year  # e.g. 365.0 if a year-based sim
        effective_decay = p.decay_rate / rate_conversion

        # Get previous CFU from the buffer to apply decay
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        # Simple exponential decay
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_decay * sim.dt)
        return


    def update_results(self):
        """
        Store the data from this timestep's state into the sim results object.
        """
        ti = self.sim.ti
        # Use the previous timestep's data in results to match how some modules handle state updates
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results['cfu_num'][ti]  = self.results['cfu_conc'][ti] * self.pars.volume
        return
