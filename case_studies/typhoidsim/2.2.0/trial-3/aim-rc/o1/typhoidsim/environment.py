"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']

# Simple constant used for converting a decay rate provided in 1/day to 1/year
DAY_TO_YEAR = 1.0/365.0

class EnvironmentalPool(ss.Demographics):
    """
    A module for simulating contamination in an environmental reservoir, with 
    decaying concentration of bacteria in the environment.

    Parameters:
        init_cfu (float) : Initial level of CFUs in the environment
        decay_rate (float) : Decay rate in 1/day, e.g., with c = init_cfu*exp(-decay_rate*t)
        volume (float) : Volume of the reservoir (units context dependent)
        acceptable_level (float) : If used, threshold beyond which CFUs are considered unsafe
        transmission (dict): Contains sub-parameters including:
            rel_trans (float) : Relative transmissibility factor
            shedding_rate (float): Rate at which infectious people shed CFUs per day
            env2ppl_exposure_rate (Dist): Distribution controlling daily exposures from environment

    This class tracks the concentration of CFUs via an internal buffer. The main
    array cfu_conc stores, on each timestep, the concentration (in CFUs per volume).
    Additionally, a smaller buffer array cfu_conc_buffer is used for referencing 
    the concentration from the previous steps, in case calculations need the 
    history at a shorter (sub-timestep) resolution.

    The main methods are init_pre(), update(), and update_results():

        - init_pre()  : Called before the simulation starts; initialize the CFU arrays.
        - update()    : Called at each timestep; update the environmental concentration
                        based on decay (and if extended, could incorporate shedding or
                        other processes).
        - update_results(): Store the current concentration and computed total CFUs 
                            into the simulation's results structure.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()

        # Define our parameters
        self.define_pars(
            init_cfu=0.0,
            decay_rate=0.3,
            volume=1.0,
            acceptable_level=600.0,
            transmission=sc.objdict(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # We store the main concentration array and a small buffer for references
        self.buffer_isteps = 2
        self.cfu_conc_buffer = None  # Will be created in init_pre()
        self.cfu_conc = None        # Will be created in init_pre()

        return

    def init_results(self):
        """
        Initialize results arrays for storing concentration (cfu_conc) and total 
        number of CFUs (cfu_num).
        """
        super().init_results()
        npts = self.sim.t.npts
        self.define_results(
            ss.Result(name='cfu_conc', module=self.name, shape=npts, dtype=float,
                      scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num',  module=self.name, shape=npts, dtype=int,
                      scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Called before the simulation begins. Create arrays for the concentration
        and fill them with the initial CFU values.
        """
        super().init_pre(sim)

        npts = sim.t.npts
        # Create buffers
        self.cfu_conc_buffer = np.zeros(self.buffer_isteps, dtype=float)
        self.cfu_conc = np.zeros(npts, dtype=float)

        # Fill them with initial values
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        self.cfu_conc[sim.ti]    = self.pars.init_cfu

        return

    def update(self):
        """
        Update the environmental concentration each timestep.

        By default, we only apply exponential decay. 
        If extended or integrated via a connector, additional logic (e.g., shedding 
        from infectious individuals) can be added here.
        """
        sim = self.sim
        ti  = sim.ti
        p   = self.pars

        # Convert daily decay rate to per-simulation-timestep
        # If dt is in years, we convert the daily rate -> yearly -> apply dt
        # e.g. decay_rate is per day, so multiply by day->year to get per year, then dt in years
        effective_rate = (p.decay_rate * DAY_TO_YEAR)  # 1/year
        decay_factor   = np.exp(-effective_rate * sim.t.dt)

        # Use the buffer to get the previous step's CFU concentration
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay
        self.cfu_conc[ti] = prev_cfu * decay_factor

        return

    def update_results(self):
        """
        Store results from the environmental concentration array into the
        results object. 
        """
        # We store the concentration from the previous time index, to reflect
        # the final state upon finishing the step
        ti = self.sim.ti
        prev_index = ti - 1 if ti > 0 else 0
        cconc = self.cfu_conc[prev_index]

        self.results['cfu_conc'][ti] = cconc
        self.results['cfu_num'][ti]  = cconc * self.pars.volume

        # Update the buffer for the next step
        self.cfu_conc_buffer[ti % self.buffer_isteps] = cconc

        return