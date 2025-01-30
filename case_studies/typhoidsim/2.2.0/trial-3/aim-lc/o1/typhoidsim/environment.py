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
    Track CFUs (colony-forming units) in an environmental pool, allowing for
    decay plus new additions from infectious individuals.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool module.
        """
        super().__init__()
        self.define_pars(
            init_cfu       = 0,        # Initial level of CFUs in the environment
            decay_rate     = 0.3,      # Fractional daily decay rate: CFU * exp(-decay_rate * t)
            volume         = 1,        # Volume of the environmental pool (units as needed externally)
            acceptable_level = 600,    # Not used in this example; placeholder for custom checks
            transmission   = ss.Pars(
                rel_trans             = 1e-3,                    # Relative transmission multiplier
                shedding_rate         = 1.0,                      # Shedding rate of CFUs per day from infected
                env2ppl_exposure_rate = ss.poisson(lam=2.0),      # Poisson process for daily exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track CFU concentrations with a small buffer for convenience
        self.buffer_isteps = 2  # Number of recent timesteps to store
        self.sv = typ.StateVariables(self.name)  # Container for external pattern tracking
        return

    def init_results(self):
        """
        Initialize results arrays for this module.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False,
                      label='Current CFU concentration',
                      shape=self.t.npts, timevec=self.t.timevec),
            ss.Result('cfu_num', dtype=int, scale=False,
                      label='Current total CFUs',
                      shape=self.t.npts, timevec=self.t.timevec),
        )
        return

    def init_pre(self, sim):
        """
        Perform all pre-initialization steps prior to the simulation run.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Initialize any custom pattern/state-variable objects used internally.
        """
        # Create arrays to store concentration data:
        npts = self.t.npts  # Number of timesteps
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self):
        """
        Set the initial CFU level at the start of the simulation.
        """
        # Fill the concentration buffer with init_cfu
        self.sv.cfu_conc_buffer[:]       = self.pars.init_cfu
        self.sv.cfu_conc[self.ti]        = self.pars.init_cfu
        return

    def step(self):
        """
        Update the environmental CFU concentration each timestep.
        """
        ti = self.ti  # Current time index
        dt = self.t.dt
        p = self.pars

        # Convert daily decay rate to this sim's time unit (e.g. years):
        # If the sim is in years, a daily decay ~ 1/365. Customize if needed.
        effective_rate = (p.decay_rate / tyd.day2year)

        # Pull prior concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Decay the CFU concentration exponentially
        new_cfu_conc = prev_cfu * np.exp(-effective_rate * dt)
        self.sv.cfu_conc[ti] = new_cfu_conc

        # Update the circular buffer for the next step
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu_conc
        return

    def update_results(self):
        """
        Store the current CFU concentration and number of CFUs in results.
        """
        ti = self.ti
        # Use the *previous* step's computed value (ti-1), or keep it at ti if desired
        cfu_val = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results.cfu_conc[ti] = cfu_val
        self.results.cfu_num[ti]  = cfu_val * self.pars.volume
        return