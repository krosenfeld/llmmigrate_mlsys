# environments.py

"""
Define environments for Starsim usage
"""

import numpy as np
import sciris as sc
import starsim as ss


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Define an environmental pool that undergoes decay (for example,
    for bacteria in water). On each timestep, the environmental CFU
    (colony-forming unit) concentration decays exponentially, while
    agents can also "shedding_rate" more into it. Demonstration only;
    logic for reshedding, exposure, etc. can be expanded as needed.

    This module stores a timeseries of CFUs, plus a short buffer
    to access recent CFU values without referencing the full timeseries.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Create the environmental pool module.

        Args:
            pars (dict): Dictionary of parameters for this module (see define_pars).
            metadata (dict): Not used here (placeholder).
            **kwargs: Additional parameter overrides.
        """
        super().__init__()
        self.define_pars(
            init_cfu    = 0.0,          # Initial CFU concentration
            decay_rate  = 0.3,          # Decay rate (per day)
            volume      = 1.0,          # Volume of the environment
            acceptable_level = 600.0,   # For external usage, e.g. an intervention threshold
            transmission = dict(
                rel_trans             = 1e-3,                         # Relative environmental transmission multiplier
                shedding_rate         = 1.0,                           # Shedding rate of CFUs per infectious agent (per day)
                env2ppl_exposure_rate = ss.poisson(lam=2.0),           # Poisson daily exposure events for environment
            ),
        )
        self.update_pars(pars, **kwargs)

        # We maintain a short buffer of CFU values plus a full timeseries
        self.buffer_isteps = 2   # Number of recent timesteps to store in the buffer
        self.cfu_conc_buffer = None
        self.cfu_conc        = None

        return

    def init_results(self):
        """
        Create entries for CFU concentration and number in the results.
        """
        super().init_results()

        self.define_results(
            ss.Result(name='cfu_conc', label='Current CFU concentration',  shape=self.sim.npts, dtype=float, scale=False),
            ss.Result(name='cfu_num',  label='Current number of CFUs',     shape=self.sim.npts, dtype=float, scale=False),
        )
        return

    def init_pre(self, sim):
        """
        Initialize the module with simulation information.
        """
        super().init_pre(sim)
        npts = sim.npts

        # Create arrays to store CFU concentration over time plus a short buffer
        self.cfu_conc = np.zeros(npts, dtype=float)
        self.cfu_conc_buffer = np.zeros(self.buffer_isteps, dtype=float)

        # Fill initial conditions
        self.cfu_conc[sim.ti] = self.pars.init_cfu
        self.cfu_conc_buffer[:] = self.pars.init_cfu

        return

    def step(self):
        """
        Decay the environmental concentration. The decay_rate is interpreted
        as being per day, but the simulation's dt may be in years, days, etc.
        Thus, we scale accordingly. This logic can be extended to account for
        net inflows/outflows (e.g., "shedding_rate"), if desired.
        """
        sim = self.sim
        ti  = sim.ti
        p   = self.pars

        # Convert a "per day" rate to the current sim timestep
        dt_days = sim.t.dt_year * 365.0
        effective_rate = p.decay_rate * dt_days

        idx = (ti % self.buffer_isteps)
        prev_cfu = self.cfu_conc_buffer[idx]

        # Exponential decay
        new_cfu = prev_cfu * np.exp(-effective_rate)
        self.cfu_conc[ti] = new_cfu

        # Update the buffer with the newly computed value
        self.cfu_conc_buffer[idx] = new_cfu
        return

    def update_results(self):
        """
        Update the timeseries results: store CFU concentration and CFU count
        each timestep. By default, we store the 'previous' step's values to
        allow for interactions that happen at the same time slice.
        """
        super().update_results()
        ti = self.sim.ti

        # Use previous step if desired. Adjust indexing if a different convention is needed.
        if ti > 0:
            store_index = ti - 1
        else:
            store_index = 0

        self.results.cfu_conc[ti] = self.cfu_conc[store_index]
        self.results.cfu_num[ti]  = self.cfu_conc[store_index] * self.pars.volume
        return