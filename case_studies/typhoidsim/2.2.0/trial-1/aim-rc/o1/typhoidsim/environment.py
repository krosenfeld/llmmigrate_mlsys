"""
Define environments
"""
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


# Simple conversion from days to years
DAY2YEAR = 1.0/365.0


class EnvironmentalPool(ss.Demographics):
    """
    A module representing an environmental pool of colony-forming units (CFUs).
    By default, it tracks CFU concentration in a well-mixed environment
    and decays these CFUs at a user-specified rate.

    The user can optionally expand this class to add logic for shedding from
    infected agents or for interventions that reduce CFU concentration.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the environmental pool.

        Args:
            pars (dict): parameters for this module; keys may include:
                - init_cfu (float): Initial concentration of CFUs in the environment (units: CFUs/volume).
                - decay_rate (float): Per-day decay rate of CFUs (exponential).
                - volume (float): Assumed volume of the environmental pool, e.g., liters.
                - acceptable_level (float): Reference threshold (e.g., CFU/ml), not currently used here.
                - transmission (dict): Additional dictionary of sub-parameters. For example:
                    * rel_trans (float): Multiplicative factor for environment-to-person transmission.
                    * shedding_rate (float): Rate at which infectious people shed CFUs into the environment.
                    * env2ppl_exposure_rate (starsim Dist): Dist for daily environment-person exposures.
            metadata (dict): optional metadata (not currently used).
            kwargs (dict): other arguments to be passed into update_pars().
        """
        super().__init__()
        self.define_pars(
            init_cfu=0.0,       # Initial CFU concentration in environment
            decay_rate=0.3,     # Daily decay rate of CFUs
            volume=1.0,         # Volume of the environmental pool
            acceptable_level=600.0,  # CFU threshold (not used in current logic)
            transmission=dict(  # Sub-parameters for potential expansions
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # Typically, environment-based modules track a single or small set of shared states 
        # rather than one state per agent. 
        # Here, we store a rolling buffer of CFU concentrations for a few timesteps.
        self.buffer_isteps = 2
        self.cfu_conc_buffer = [0.0]*self.buffer_isteps
        self.current_cfu_conc = 0.0  # The current CFU concentration
        return

    def init_results(self):
        """
        Initialize or define results for tracking CFU concentration and total CFUs.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  dtype=float, scale=False, label='Current total CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts. Sets up the initial CFU state.
        """
        super().init_pre(sim)
        for i in range(self.buffer_isteps):
            self.cfu_conc_buffer[i] = self.pars.init_cfu
        self.current_cfu_conc = self.pars.init_cfu
        return

    def step(self):
        """
        Update the concentration of CFUs in the environment each timestep.
        Decay is handled here; expansions could include shedding from infected people.
        """
        # Convert daily rate to per-year if the simulation uses years as the unit
        # e.g. if dt=1 => one year, if dt=1/365 => one day, etc.
        dt = self.t.dt
        daily_rate = self.pars.decay_rate
        effective_rate = daily_rate / DAY2YEAR * dt

        # Retrieve the CFU from the previous buffer slot
        prev_cfu = self.cfu_conc_buffer[self.ti % self.buffer_isteps]

        # Apply exponential decay
        new_cfu = prev_cfu * np.exp(-effective_rate)

        # Store the updated CFU concentration
        self.current_cfu_conc = new_cfu
        self.cfu_conc_buffer[self.ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Store results in the result arrays. By default, use the CFU from the 'previous'
        time index to reflect environmental exposure during that timestep.
        """
        super().update_results()
        if self.ti > 0:
            cfu_now = self.cfu_conc_buffer[(self.ti-1) % self.buffer_isteps]
        else:
            cfu_now = self.current_cfu_conc

        self.results['cfu_conc'][self.ti] = cfu_now
        self.results['cfu_num'][self.ti]  = cfu_now * self.pars.volume
        return