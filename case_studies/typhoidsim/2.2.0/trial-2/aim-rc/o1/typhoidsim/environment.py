Below is an example of how you might refactor your “EnvironmentalPool” code to fit cleanly into Starsim’s module system. The core functionality is the same as your original code, but the references to external “typhoidsim” modules have been removed or replaced with native Starsim approaches (e.g., using time_ratio() for unit conversions, storing environmental CFU levels via local buffers and Results, etc.).

--------------------------------------------------------------------------------
"""
Define an environmental transmission module for Starsim
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    An example Demographics-derived class modeling an environmental pool
    of contamination (e.g., coliform bacteria), which decays each day and
    may serve as a transmission route to agents in the simulation.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__()

        # Define default parameters
        self.define_pars(
            init_cfu       = 0.0,       # Initial CFUs in the environment
            decay_rate     = 0.3,       # Daily decay rate in 1/day
            volume         = 1.0,       # Environmental pool volume
            acceptable_lvl = 600.0,     # CFU threshold (not currently used)
            transmission   = sc.objdict(  # Example sub-dict for future expansions
                rel_trans             = 1e-3,           # Relative environment -> person multiplier
                shedding_rate         = 1.0,            # Shedding rate from infectious persons into env
                env2ppl_exposure_rate = ss.poisson(lam=2.0),
            ),
        )
        # Update user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Internally store a small buffer for the last 2 timesteps
        self.buffer_isteps = 2
        self.cfu_conc_buffer = None
        return

    def init_results(self):
        """
        Create results arrays for CFU concentration and total CFU count.
        """
        super().init_results()
        # Define arrays for the entire simulation time
        npts = self.sim.t.npts
        self.define_results(
            ss.Result('cfu_conc', dtype=float, shape=npts,
                      scale=False, label='Environment CFU concentration'),
            ss.Result('cfu_num',  dtype=float, shape=npts,
                      scale=False, label='Total CFUs in environment'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize before the simulation starts.

        This step creates a small rolling buffer to hold CFU levels for
        the last few timesteps so we can apply exponential decay and
        preserve prior values if needed.
        """
        super().init_pre(sim)
        # Initialize the buffer with the starting concentration
        self.cfu_conc_buffer = np.full(self.buffer_isteps,
                                       fill_value=self.pars.init_cfu,
                                       dtype=float)
        return

    def step(self):
        """
        Update the environment each timestep by applying exponential decay
        to the previously stored CFU level.

        Note: the parameter decay_rate is in decays per day; if sim is
        in a different unit, we convert dt to days automatically.
        """
        # Basic references
        ti = self.ti
        p = self.pars

        # Convert the sim's dt from sim's units into days
        # e.g. if sim is in years, factor ~ 365 * dt
        factor = ss.time_ratio(
            unit1=self.t.unit, dt1=self.t.dt,  # from the sim
            unit2='day',       dt2=1.0         # to days
        )

        # Retrieve the prior step's concentration
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply an exponential decay of CFUs
        new_cfu = prev_cfu * np.exp(-p.decay_rate * factor)

        # Store updated value in the buffer
        self.cfu_conc_buffer[(ti + 1) % self.buffer_isteps] = new_cfu

        # Save to results arrays this timestep
        self.results.cfu_conc[ti] = new_cfu
        self.results.cfu_num[ti]  = new_cfu * p.volume
        return

    def update_results(self):
        """
        Automatically called after step() to finalize result values, if needed.
        Here it is left empty since step() already sets our results directly.
        """
        # If you want to precompute or adjust results further, you can
        # do so here before the end of the timestep is finalized.
        return

    # Optionally, override finalize() if you need any
    # final computations after the simulation completes.
    # def finalize(self):
    #     super().finalize()
    #     return
--------------------------------------------------------------------------------

Explanation of important changes:

• Removed references to “typhoidsim.patterns” and “typhoidsim.defaults” and replaced them with standard Starsim or numpy constructs (e.g., a plain numpy buffer to store CFU concentrations, plus a Windows-like shift using (ti+1)%2 indexing).  
• Used time_ratio() to convert from the simulation’s native timestep to days, which keeps your daily decay_rate unit consistent regardless of whether the sim is in days, years, or months.  
• Switched from custom “StateVariables” to Starsim’s recommended approach: a small local buffer cfu_conc_buffer for rolling values, plus Results for storing data at each timestep.  
• Replaced default_pars(...) with define_pars(...), consistent with how Demographics modules (e.g. in starsim/demographics.py) set parameters.  
• Consolidated environment data into a single module, with quantity updates happening in step(); logging in results arrays happens there as well.  

This ensures your environment-level parameter, initialization, stepping, and result collection follow the same pattern as other Starsim modules.