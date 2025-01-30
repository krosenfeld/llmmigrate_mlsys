"""
Define environments
"""
import numpy as np
import sciris as sc
import starsim as ss

# These imports appear to be specific to TyphoidSim; kept for user-defined references
import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    An environmental module that tracks colony forming units (CFUs) and introduces
    environmental transmission dynamics.

    This class can be included in the Sim as a module via:
        sim = ss.Sim(...)
        sim.people
        sim.demographics += EnvironmentalPool(pars=dict(...))

    Key parameters defined here (and updated with self.update_pars()):
        - init_cfu (float): initial CFUs in the environment
        - decay_rate (float): exponential decay in CFUs per day
        - volume (float): volume of the environmental pool
        - acceptable_level (float): placeholder for interventions (not used directly)
        - transmission (dict-like):
            * rel_trans     (float): environment → person multiplier
            * shedding_rate (float): CFU shedding rate from infected persons
            * env2ppl_exposure_rate (Dist): number of exposures per day
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Define parameters in starsim style
        self.define_pars(
            init_cfu=0,         # Initial CFU level
            decay_rate=0.3,     # Fraction decaying per day
            volume=1,           # Volume of the environmental reservoir
            acceptable_level=600,  # Placeholder usage
            transmission=sc.objdict(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # Create a container for environment-level variables (instead of agent-level states)
        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = 2  # Number of previous timesteps to store in the buffer
        return

    def init_results(self):
        """
        Initialize results arrays for this module.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  dtype=int,   scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Actions to be carried out during the sim initialization phase (before sim.people etc. are set).
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create the “StateVariable” arrays used for storing environment-level data.
        """
        npts = self.t.npts  # total timesteps
        name = self.name

        # “cfu_conc” is stored for every step, “cfu_conc_buffer” for just a short rolling history
        self.sv += [
            typ.StateVariable(name, 'cfu_conc', npts, dtype=float),
            typ.StateVariable(name, 'cfu_conc_buffer', self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Initialize the environmental CFU pool with the user-specified initial CFU level.
        """
        # Fill the short-term buffer
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu

        # Assign initial value for the first timestep
        ti = self.ti
        self.sv.cfu_conc[ti] = self.pars.init_cfu
        return

    def step(self):
        """
        Update the concentration of CFUs in the environment on each timestep.
        """
        ti = self.ti
        p = self.pars
        sim_dt = self.t.dt

        # Convert the (daily) decay rate to the sim’s time unit scale (assumes day→year if self.t.unit='year')
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # if unit is 'year'

        # Pull the previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        new_cfu = prev_cfu * np.exp(-effective_rate * sim_dt)

        # Store the new CFU back into the array
        self.sv.cfu_conc[ti] = new_cfu
        # Also refresh the buffer with this new value
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Store environment values into the results object for loading/plotting.
        Typically called after all other modules have updated on this timestep.
        """
        super().update_results()
        ti = self.ti

        # Store the “previous” (i.e. this-step) CFU concentration in the results
        # since step() has already advanced “cfu_conc[ti]”
        if ti > 0:
            cfu_now = self.sv.cfu_conc[ti - 1]
        else:
            cfu_now = self.sv.cfu_conc[ti]

        self.results.cfu_conc[ti] = cfu_now
        self.results.cfu_num[ti]  = cfu_now * self.pars.volume
        return