"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A simple example of a module that tracks an environmental pool of colony-forming
    units (CFUs), subject to decay over time.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Replace default_pars() with define_pars(), but otherwise keep functionality
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment
            decay_rate=0.3,        # Decay rate of environmental CFUs in 1/day
            volume=1,              # Volume of the environmental pool (units can vary)
            acceptable_level=600,  # CFU/volume (not currently used)
            transmission=ss.Pars(
                rel_trans=1e-3,                      # Environmental route exposure multiplier
                shedding_rate=1.0,                   # Rate agents shed CFUs per day
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson for how many daily exposures occur
            ),
        )
        self.update_pars(pars, **kwargs)

        # This object tracks some variables that are not per-agent
        self.sv = typ.StateVariables(self.name)

        # Length (in timesteps) of the buffer storing CFU concentration history
        self.buffer_isteps = 2  
        return

    def init_results(self):
        """
        Initialize any results needed, e.g. for plotting or exporting.
        """
        npts = self.sim.npts
        self.define_results(
            ss.Result('cfu_conc', shape=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=npts, dtype=int,   scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Perform any initializations prior to the simulation run,
        including setting up states and initial values.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """
        Initialize the custom StateVariable objects that store CFU concentration
        both on the current timestep and as a small buffered history.
        """
        npts = self.sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,              dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self, sim):
        """
        Fill any initial conditions for the CFU variables. By default, set them
        to the user-supplied init_cfu value, both for the buffer and current day.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def step(self):
        """
        Single timestep update of the environmental pool, decaying CFUs in proportion
        to the specified decay rate. Could be extended to model external additions.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert from daily to the sim's time unit (usually yearly, so divide by day2year)
        effective_rate = p.decay_rate / tyd.day2year

        # Pull a value for the previously stored concentration
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Compute new CFU concentration -- in principle, add shedding into environment here
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        """
        Record the current CFU concentration into the results arrays,
        multiplied by volume to get the total number of CFUs present.
        """
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti-1]
        self.results['cfu_num'][ti]  = self.sv.cfu_conc[ti-1] * self.pars.volume
        return