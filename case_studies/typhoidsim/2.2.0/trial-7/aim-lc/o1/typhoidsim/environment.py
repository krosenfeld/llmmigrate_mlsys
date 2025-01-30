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
    An example module representing an environmental pool of typhoid CFU (colony-forming units).

    Tracks CFU concentration in the environment, which increases via infected
    individuals shedding bacteria and decreases via an exponential decay.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool module.

        Args:
            pars (dict): user-defined parameters for this module
            metadata (dict): optional metadata for this module
            kwargs (dict): any additional parameters to be passed after pars
        """
        super().__init__(name='env_pool', label='Environmental Pool')
        # Define parameters
        self.define_pars(
            init_cfu      = 0.0,          # Initial level of CFUs in the environment
            decay_rate    = 0.3,          # Decay rate in 1/day (converted to per year in step())
            volume        = 1.0,          # Units are user-defined (e.g., liters or m^3)
            acceptable_level = 600.0,     # Not currently used, included for demonstration
            transmission  = ss.Pars(
                rel_trans               = 1e-3,           # Exposure multiplier
                shedding_rate           = 1.0,            # Infectious agents’ daily shedding rate
                env2ppl_exposure_rate   = ss.poisson(lam=2.0),  # Daily exposure events from environment
            ),
        )
        # Update any user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Additional tracking of CFU state variables (not on a per-agent basis)
        self.sv = typ.StateVariables(self.name)

        # Buffer for CFU concentration history (used in the step() method)
        self.buffer_isteps = 2

        return

    def init_results(self):
        """
        Initialize the result arrays for CFU concentration and count.
        """
        super().init_results()  # Call the parent to set up the result structure
        npts = self.t.npts       # The number of timesteps in the sim

        self.define_results(
            ss.Result(name='cfu_conc', shape=npts, dtype=float, scale=False,
                      label='Current CFU concentration'),
            ss.Result(name='cfu_num',  shape=npts, dtype=int,   scale=False,
                      label='Current total CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Prepare the module, including state variable initialization.
        Called automatically by the Sim before the simulation begins.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create StateVariable objects for storing the environmental CFU concentration
        and a small buffer for looking back a few timesteps.
        """
        npts = self.t.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,              dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Initialize the environmental pool with the user-specified CFU level.
        """
        init_val = self.pars.init_cfu
        self.sv.cfu_conc_buffer[:]          = init_val
        self.sv.cfu_conc[self.ti]           = init_val
        return

    def step(self):
        """
        Advance the environmental CFU concentration by one timestep
        based on decay and any other relevant processes.
        """
        ti = self.ti
        dt = self.t.dt
        p  = self.pars

        # Convert daily decay to simulation's timescale (usually per year if dt=1.0 is in years)
        daily_decay_rate = p.decay_rate
        decay_rate_annual = daily_decay_rate / tyd.day2year  # day2year is from typhoidsim.defaults

        # Get the previous CFU from the small buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Standard exponential decay model for the environment
        new_cfu = prev_cfu * np.exp(-decay_rate_annual * dt)

        # Store new CFU in the main array and in the buffer
        self.sv.cfu_conc[ti] = new_cfu
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Record the environmental CFU results into the official results objects.
        Called automatically at the end of each timestep.
        """
        ti = self.ti
        # For convenience, store the CFU from the end of the previous step
        cfu_val = self.sv.cfu_conc[ti]
        self.results.cfu_conc[ti] = cfu_val
        self.results.cfu_num[ti]  = int(cfu_val * self.pars.volume)
        return

    def finalize(self):
        """
        Any final post-processing at the end of the simulation.
        """
        super().finalize()  # Finalize the module as needed
        return