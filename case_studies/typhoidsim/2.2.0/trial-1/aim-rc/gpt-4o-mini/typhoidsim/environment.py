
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
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs (fraction that decay in 1 day).
            volume=1,              # Assumed volume of the environmental pool.
            acceptable_level=600,   # Acceptable CFU/volume, typically expressed in CFU/ml.
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure multiplier for environmental transmission.
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs into the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures to the environment.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents.
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in timesteps.
        return

    def init_results(self):
        npts = self.sim.t.npts  # Use time points from the simulation.
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """ Initialize with sim information. """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion.
        return

    def init_svs(self):
        """ Initialize StateVariable objects. """
        npts = self.sim.t.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """ Initialize the environmental pool concentration. """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the buffer with initial CFU values.
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu     # Set the initial concentration.
        return

    def update(self):
        """ Update the environmental pool concentration. """
        sim = self.sim
        ti = sim.ti
        p = self.pars
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # Transform to yearly rate.

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)  # Update concentration.
        return

    def update_results(self):
        """ Update results based on current CFU concentration. """
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        return
