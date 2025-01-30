"""
Typhoid model.
"""

import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# The disease module
__all__ = ["Typhoid"]
# Context-specific functions that can be used as parameters of the Typhoid module 
__all__ += ["unexp2sus_childhood_prob_function_gauld2018",]

class Typhoid(ss.Module):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        
        # Define states
        self.states = ss.States([
            ss.State('susceptible', bool, default=False),
            ss.State('infected', bool, default=False),
            ss.State('unexposed', bool, default=True),
            ss.State('prepatent', bool, default=False),
            ss.State('acute', bool, default=False), 
            ss.State('subclinical', bool, default=False),
            ss.State('chronic', bool, default=False),
            ss.State('recovered', bool, default=False),
            ss.State('infected_ever', bool, default=False),
            
            ss.State('n_exposures', float, default=0.0),
            ss.State('exposure_amount', float, default=0.0),
            ss.State('cfu_dose_per_exposure', float, default=0.0),
            ss.State('cfu_dose', float, default=0.0),
            ss.State('infectiousness', float, default=0.0),
            ss.State('n_infections', float, default=0.0),
            ss.State('susceptibility', float, default=1.0),
            ss.State('immunity_acquired', float, default=0.0),
            
            ss.State('p_resp', float, default=0.0),
            ss.State('p_infc', float, default=0.0), 
            ss.State('p_route', float, default=0.0),
            ss.State('infc_origin', float),
            
            ss.State('rel_sus', float, default=1.0),
            ss.State('rel_trans', float, default=1.0),
            
            ss.State('ti_infected', float),
            ss.State('ti_susceptible', float),
            ss.State('ti_prepatent', float),
            ss.State('ti_subclinical', float),
            ss.State('ti_acute', float),
            ss.State('ti_seek_trtmnt', float),
            ss.State('ti_chronic', float),
            ss.State('ti_recovered', float),
            ss.State('ti_dead', float),
        ])

        # Define parameters
        self.pars = ss.Pars([
            ss.Par('init_prev', ss.bernoulli(p=0.005)),
            ss.Par('p_unexp2sus_6m', ss.bernoulli(p=0.14)),
            ss.Par('p_unexp2sus_3y', ss.bernoulli(p=0.29)),
            ss.Par('p_unexp2sus_6y', ss.bernoulli(p=0.61)),
            # ... rest of parameters
        ])

        # Update parameters
        self.update_pars(pars)

        # Initialize results
        self.results = ss.Results([
            ss.Result('prevalence', float),
            ss.