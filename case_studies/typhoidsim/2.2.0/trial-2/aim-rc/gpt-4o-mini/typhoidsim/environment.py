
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
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        self.define_pars(
            init_cfu=0,  # Initial level of CFUs in the environment.
            decay_rate=0.3,  # Decay rate of environmental CFUs (fraction decayed per day).
            volume=1,  # Assumed volume of the environmental pool.
            acceptable_level=600,  # CFU/volume, threshold for environmental monitoring.
            transmission=ss.Pars(
                rel_trans=1e-3,  # Exposure multiplier for interventions.
                shedding_rate=1.0,  # Rate of shedding CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for environmental exposure.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables for the environmental pool
        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = 2  # Length of concentration buffer in timesteps
        return

    def init_results(self):
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialise the environmental pool of contagion
        return

    def init_svs(self):
        """ Initialise StateVariable objects """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu     # Fill initial conditions
        return

    def update(self):
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate decay
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # Transform to yearly rate

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)  # Update CFU concentration
        return

    def update_results(self):
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        return
