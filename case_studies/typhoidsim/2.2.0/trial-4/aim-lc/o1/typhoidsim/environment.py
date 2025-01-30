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
    A module representing an environmental pool of CFUs (colony-forming units).
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the environmental pool module.

        Args:
            pars (dict): Parameters for this module
            metadata (dict): Optional metadata about this module
            kwargs (dict): Additional parameters to update
        """
        super().__init__()  # Initialize from Demographics (or Module)
        self.define_pars(
            init_cfu=0,           # Initial number or concentration of CFUs.
            decay_rate=0.3,       # Daily fraction of CFUs that decay; see step().
            volume=1,             # Environmental volume or scale factor.
            acceptable_level=600,  # CFUs per volume; not currently used.
            transmission=ss.Pars(
                rel_trans=1e-3,                           # Relative transmission from environment.
                shedding_rate=1.0,                        # Rate at which infectious PEOPLE shed CFUs/day.
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Poisson dist for env→people exposures/day.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Keep track of additional state variables via a separate class if desired
        self.sv = typ.StateVariables(self.name)

        # We store a small buffer of previous concentrations to read from
        self.buffer_isteps = 2

        return

    def init_results(self):
        """
        Define the results for this module. Called after the sim is linked in init_pre().
        """
        super().init_results()
        npts = self.sim.npts
        self.define_results(
            ss.Result('cfu_conc', shape=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=npts, dtype=int,   scale=False, label='Current CFU count')
        )
        return

    def init_pre(self, sim):
        """
        Initialize prior to the main simulation. Called by the sim during sim.init().
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """
        Initialize additional state variables via self.sv.
        """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc",        npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """
        Set the initial environmental CFU concentration.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def step(self):
        """
        Called each simulation step to update the environmental CFU concentration.

        The environment (concentration) is modeled as decaying exponentially at
        the rate given by self.pars.decay_rate, converted to per-year if the sim
        is in years, etc.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert daily decay rate to the sim's time unit, e.g. dt in years
        daily_rate = p.decay_rate
        effective_rate = daily_rate / tyd.day2year  # day2year from typhoidsim.defaults
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay for each timestep
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.t.dt)

        return

    def update_results(self):
        """
        Store the environmental CFU concentration and total CFUs in the results.
        """
        ti = self.sim.ti
        cfu = self.sv.cfu_conc[ti-1]  # The last computed value
        self.results['cfu_conc'][ti] = cfu
        self.results['cfu_num'][ti]  = cfu * self.pars.volume
        return