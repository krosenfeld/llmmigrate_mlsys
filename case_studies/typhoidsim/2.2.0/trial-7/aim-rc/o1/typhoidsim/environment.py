# Refactored code (save as e.g. environments.py)
"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']

# Optionally define or import day-to-year conversion (formerly from typhoidsim.defaults)
DAY2YEAR = 1.0/365.0

# Simple local classes to mimic the "StateVariables" style from external code
# so that we can store arrays by attribute name, e.g. self.sv.cfu_conc_buffer[:]
class StateVariable:
    """
    Simple container that holds a NumPy array of values with a certain length.
    """
    def __init__(self, module_name, var_name, length, dtype=float):
        self.module_name = module_name
        self.name = var_name
        self.values = np.zeros(length, dtype=dtype)

    def __getitem__(self, ind):
        return self.values[ind]

    def __setitem__(self, ind, val):
        self.values[ind] = val


class StateVariables:
    """
    A container to hold multiple StateVariable objects and expose them
    as attribute-based arrays. E.g. if you do:
        self.sv += [StateVariable("env", "cfu_conc", 10)]
    then you can refer to:
        self.sv.cfu_conc[3] = 5.0
    """
    def __init__(self, module_name):
        self.module_name = module_name
        # we store them in a dict so that adding new variables works
        self._statevars = {}

    def __iadd__(self, sv_list):
        for sv in sv_list:
            varname = sv.name
            self._statevars[varname] = sv
            # Create a shorthand so we can say self.sv.<variable> → array
            setattr(self, varname, sv.values)
        return self

    def __repr__(self):
        keys = self._statevars.keys()
        return f'<StateVariables for {self.module_name}; vars={list(keys)}>'


class EnvironmentalPool(ss.Demographics):
    """
    Example of an environmental pool where a certain concentration of
    colony-forming units (CFUs) decays over time and can serve as a transmission
    source. This class inherits from ss.Demographics for time-step alignment, but
    in practice any ss.Module subtype could be used.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Use starsim’s define_pars + update_pars pattern:
        self.define_pars(
            init_cfu     = 0.0,     # Initial level of CFUs in the environment
            decay_rate   = 0.3,     # Decay fraction (1/day), i.e. cfu(t)=cfu(t0)*exp(-decay_rate*days)
            volume       = 1.0,     # Volume of the environmental pool (units: user-defined)
            acceptable_level = 600, # Not currently used, but could be used by an intervention
            transmission = dict(
                rel_trans             = 1e-3,        # Multiplier for environmental transmission
                shedding_rate         = 1.0,         # CFU shedding per day from infectious individuals
                env2ppl_exposure_rate = ss.poisson(lam=2.0), # Poisson rvs for daily # exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # A place to hold our ephemeral state variables -- arrays that track CFU concentrations
        self.sv = StateVariables(self.name)

        # We'll keep a small ring buffer for CFU concentration, e.g. up to 2 timesteps' worth
        self.buffer_isteps = 2

    def init_results(self):
        """
        Define which arrays to store permanently as results. This is standard starsim usage:
        a result can be plotted after the simulation is complete.
        """
        super().init_results()
        npts = self.sim.t.npts  # Number of timesteps
        self.define_results(
            ss.Result(self.name, 'cfu_conc', npts,  dtype=float, scale=False, label='CFU Concentration'),
            ss.Result(self.name, 'cfu_num',  npts,  dtype=float, scale=False, label='Number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Called once by the Sim object before the simulation starts.
        We'll create the arrays needed to track CFUs over time.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()

    def init_svs(self):
        """
        Create the required StateVariable arrays, storing them in self.sv.
        """
        npts = self.sim.t.npts
        self.sv += [
            StateVariable(self.name, "cfu_conc",        npts,             dtype=float),
            StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]

    def init_env_pool(self):
        """
        Initialize CFU concentration in the environment, at step 0.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[0]        = self.pars.init_cfu

    def step(self):
        """
        The crucial method where the environment is updated. Called each timestep
        by the simulation's loop (via Demographics).
        """
        # First, we always call super().step() for a demographic module if needed:
        super().step()

        ti = self.ti
        if ti == 0:
            return  # No update needed for the first step

        # Probability of CFU decay
        daily_decay  = self.pars.decay_rate
        # Convert daily rate to time units consistent with the simulation dt (often years)
        eff_decay    = daily_decay / DAY2YEAR
        dt           = self.t.dt  # e.g. how many years per step
        prev_index   = (ti - 1) % self.buffer_isteps
        prev_cfu     = self.sv.cfu_conc_buffer[prev_index]
        # Simple exponential decay
        new_cfu      = prev_cfu * np.exp(-eff_decay * dt)

        # We could also add the effect of shedding into the environment if desired.
        # For example:
        #    new_cfu += total_shedded_from_infectious_agents * dt
        # but for now, we only demonstrate the decay.

        self.sv.cfu_conc[ti] = new_cfu
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu

    def update_results(self):
        """
        Store the newly updated environment values in the results arrays.
        Called after step() each timestep.
        """
        super().update_results()
        ti = self.ti
        # Just track the CFU at the end of this step:
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti]
        self.results.cfu_num[ti]  = self.sv.cfu_conc[ti] * self.pars.volume