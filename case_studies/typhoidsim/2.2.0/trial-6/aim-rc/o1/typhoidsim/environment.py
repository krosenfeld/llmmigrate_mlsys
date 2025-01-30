"""
Define environmental pool module
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    An example environmental pool module that tracks and decays an environmental
    pathogen level over time, and logs transmission-related results.

    This class is compatible with the starsim library and demonstrates how to
    store single non-agent variables (such as an environmental CFU concentration) 
    and record them as results each timestep.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize parameters for the environmental pool.
        
        Args:
            pars (dict): dictionary of parameters, e.g.:
                init_cfu:         initial CFU concentration in the environment
                decay_rate:       daily decay rate of environmental CFUs
                volume:           volume of the environmental pool
                acceptable_level: not currently used
                transmission:     sub-dict, e.g. with keys:
                    rel_trans: proportionate environmental exposure
                    shedding_rate: rate at which infected individuals add CFUs to the environment
                    env2ppl_exposure_rate: distribution controlling daily exposures to environment
            metadata (dict): optional, not used
            kwargs: additional parameters
        
        """
        super().__init__()
        # Define parameters
        self.define_pars(
            init_cfu = 0,            # initial environment CFU level
            decay_rate = 0.3,        # daily decay rate of CFUs (1/day)
            volume = 1,              # volume of the pool
            acceptable_level = 600,  # not currently used
            transmission = ss.Pars(
                rel_trans = 1e-3,
                shedding_rate = 1.0,
                env2ppl_exposure_rate = ss.poisson(lam=2.0),
            )
        )
        self.update_pars(pars, **kwargs)

        # For storing the environmental concentration between timesteps
        self.buffer_isteps = 2
        self.cfu_buffer = np.zeros(self.buffer_isteps, dtype=float)

        return

    def init_results(self):
        """
        Create results arrays to store environmental values over time.
        """
        super().init_results()
        npts = self.sim.t.npts
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  dtype=float, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize the environmental pool with sim information, set the CFU buffer.
        """
        super().init_pre(sim)
        self.cfu_buffer[:] = self.pars.init_cfu  # Fill the small buffer
        # Optionally record the initial condition
        if sim.t.npts:
            self.results.cfu_conc[0] = self.pars.init_cfu
            self.results.cfu_num[0]  = self.pars.init_cfu * self.pars.volume
        return

    def step(self):
        """
        Run the environmental pool logic once per timestep: decay the CFUs,
        optionally add shedding or other terms here, and record the result.
        """
        self.update()           # do main environment updates
        self.update_results()   # store environmental state in results
        return

    def update(self):
        """
        Environmental update each step. Currently includes daily exponential decay only.
        """
        ti = self.ti  # current time index
        p  = self.pars

        # Convert from sim time unit to days if necessary, using starsim's time ratio
        days_per_step = ss.time_ratio(
            unit1=self.t.unit,
            dt1=self.t.dt,
            unit2='day',
            dt2=1.0
        )
        # The previous CFU from the buffer
        prev_cfu = self.cfu_buffer[ti % self.buffer_isteps]

        # Exponential decay. If you wish to include shedding, do it here, e.g.:
        # new_cfu = (prev_cfu + some_shedding) * np.exp(- p.decay_rate * days_per_step)
        new_cfu = prev_cfu * np.exp(-p.decay_rate * days_per_step)

        # Update the buffer so the next step can find it
        self.cfu_buffer[(ti + 1) % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Store environmental concentration and CFU count in results for this timestep.
        """
        ti = self.ti
        curr_cfu = self.cfu_buffer[(ti + 1) % self.buffer_isteps]  # the 'new' CFU post-update
        self.results.cfu_conc[ti] = curr_cfu
        self.results.cfu_num[ti]  = curr_cfu * self.pars.volume
        return