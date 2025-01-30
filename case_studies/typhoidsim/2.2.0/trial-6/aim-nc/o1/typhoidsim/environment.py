import numpy as np
import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    """
    EnvironmentalPool implements an environmental reservoir of bacteria CFUs.
    Compatible with starsim v2.2.0 while retaining the original structure and logic.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        # Initialize the starsim component
        super().__init__(metadata=metadata)

        # Create default parameters (using a typical approach in starsim v2.x)
        # You can store parameters in self.pars as a dictionary or sc.objdict
        self.pars = sc.objdict(
            init_cfu=0,          # Initial CFU level in the environment
            decay_rate=0.3,      # Per-day decay rate, used in exponential decay
            volume=1,            # Volume of the environmental pool
            acceptable_level=600, # Not currently used but kept for future expansions
            transmission=sc.objdict(
                rel_trans=1e-3,         # Long-cycle exposure multiplier
                shedding_rate=1.0,      # CFUs per day that infectious people shed
                # Updated to starsim’s distribution API in v2.2.0:
                env2ppl_exposure_rate=ss.distributions.poisson(lam=2.0),
            ),
        )

        # Merge any incoming parameter overrides:
        if pars is not None:
            self.pars.update(sc.mergedicts(pars, kwargs))
        else:
            self.pars.update(kwargs)

        # State variables (not agent-level), tracked separately
        self.sv = typ.StateVariables(self.name)

        # Keep a small buffer of previous concentrations
        self.buffer_isteps = 2

    def init_results(self):
        """
        Initialize result tracking for CFU concentrations.
        Using starsim’s built-in TimeSeries objects for v2.2.0.
        """
        npts = self.sim.npts
        self.results['cfu_conc'] = ss.TimeSeries(
            length=npts, dtype=float, scale=False, label='Current CFU concentration'
        )
        self.results['cfu_num'] = ss.TimeSeries(
            length=npts, dtype=int, scale=False, label='Current number of CFUs'
        )
        return

    def init_pre(self, sim):
        """
        Called before the simulation begins, used to set up references and initial states.
        """
        super().init_pre(sim)  # Ensure parent initialization
        self.init_svs()
        self.init_env_pool(sim)  # Initialize environment with CFU
        return

    def init_svs(self):
        """
        Create state variables for storing environmental CFU concentration.
        """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """
        Fill the initial buffer and concentration states based on user-provided init_cfu.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def update(self):
        """
        Called each time step to update the environmental CFU concentration
        based on exponential decay and any future custom logic for adding CFUs.
        """
        sim = self.sim
        p   = self.pars
        ti  = sim.ti

        # Convert per-day decay to per-year if needed, or keep as per-day if dt is in days:
        # (Here, tyd.day2year is presumably a constant ~1/365, but adapt per your usage)
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # If dt is in years
        # If dt is in days, you can use simply change_rate * sim.dt

        # Pull the CFU from the buffer at the last stored time step
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)

        return

    def update_results(self):
        """
        Store current CFU concentration and total CFU count in the environment
        into results arrays.
        """
        ti = self.sim.ti
        # Record the concentration from the end of the last step
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti]
        # Multiplying by volume gives total CFU
        self.results['cfu_num'][ti]  = self.sv.cfu_conc[ti] * self.pars.volume
        return