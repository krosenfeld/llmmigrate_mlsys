import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Layer):
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize environment layer parameters and state variables.
        """
        # Call the parent Layer initializer
        super().__init__(metadata=metadata, **kwargs)

        # Define defaults in sc.objdict rather than using default_pars()
        self.pars = sc.objdict(
            init_cfu       = 0,
            decay_rate     = 0.3,
            volume         = 1,
            acceptable_level = 600,
            transmission   = sc.objdict(
                rel_trans              = 1e-3,
                shedding_rate          = 1.0,
                # Updated Poisson distribution usage:
                env2ppl_exposure_rate  = ss.distributions.poisson(rate=2.0),
            ),
        )

        # Update with user-supplied parameters
        if pars is not None:
            self.pars.update(pars)
        self.pars.update(kwargs)

        # Track a variable that does not track the state of individual agents
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # length of the concentration buffer in integer timesteps
        return


    def init_results(self):
        """
        Initialize result objects for this layer.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num',  npts, dtype=int,   scale=False, label='Current number of CFUs'),
        ]
        return


    def initialize(self, sim):
        """
        Prepare this layer using the new-style Layer initializer instead of init_pre().
        """
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t-1
        return


    def init_svs(self):
        """
        Initialize additional StateVariable objects.
        """
        npts = self.sim.npts

        self.sv += [typ.StateVariable(self.name, "cfu_conc",         npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer",  self.buffer_isteps, dtype=float)]
        return


    def init_env_pool(self, sim):
        """
        Initialize the environmental CFU concentration in the buffer array.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu  # Fill initial conditions
        return


    def update(self):
        """
        Update the CFU concentration in the environmental pool.
        """
        sim = self.sim
        ti  = sim.ti
        p   = self.pars

        # Convert decay rate from per-day to per-year if your model’s dt is in years
        effective_rate = (p.decay_rate / tyd.day2year)

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        new_cfu  = prev_cfu * np.exp(-effective_rate * sim.dt)

        # Update environmental CFU concentration
        self.sv.cfu_conc[ti] = new_cfu
        return


    def update_results(self):
        """
        Store the most recent environmental CFU values into the Result objects.
        """
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti-1]
        self.results['cfu_num'][self.sim.ti]  = self.sv.cfu_conc[self.sim.ti-1] * self.pars.volume
        return
