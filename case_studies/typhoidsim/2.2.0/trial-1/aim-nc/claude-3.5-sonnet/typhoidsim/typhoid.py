Here's the refactored code to work with starsim v2.2.0 while maintaining the same functionality and structure:

```python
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

class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        
        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.Parameter(ss.bernoulli(p=0.005)),
            
            # Natural history parameters
            p_unexp2sus_6m=ss.Parameter(ss.bernoulli(p=0.14)),
            p_unexp2sus_3y=ss.Parameter(ss.bernoulli(p=0.29)), 
            p_unexp2sus_6y=ss.Parameter(ss.bernoulli(p=0.61)),
            
            # Other parameters stay the same but wrapped in ss.Parameter()
            p_unexp2sus=ss.Parameter(ss.bernoulli(p=self.unexp2sus_prob_gauld2018)),
            unexp2sus_saturation_age=ss.Parameter(20.0),
            unexp2sus_slope=ss.Parameter(1.0),
            
            # etc...
        )

        # Update parameters
        self.update_pars(pars)

        # Define states
        self.define_states(
            # Infection states
            susceptible=ss.State(bool, default=False),
            infected=ss.State(bool, default=False),
            unexposed=ss.State(bool, default=True),
            prepatent=ss.State(bool, default=False),
            acute=ss.State(bool, default=False),
            subclinical=ss.State(bool, default=False),
            chronic=ss.State(bool, default=False),
            recovered=ss.State(bool, default=False),
            infected_ever=ss.State(bool, default=False),
            
            # Immunity states 
            n_exposures=ss.State(float, default=0.0),
            exposure_amount=ss.State(float, default=0.0),
            cfu_dose_per_exposure=ss.State(float, default=0.0),
            cfu_dose=ss.State(float, default=0.0),
            infectiousness=ss.State(float, default=0.0),
            n_infections=ss.State(float, default=0.0),
            susceptibility=ss.State(float, default=1.0),
            immunity_acquired=ss.State(float, default=0.0),
            
            # Probability states
            p_resp=ss.State(float, default=0.0),
            p_infc=ss.State(float, default=0.0), 
            p_route=ss.State(float, default=0.0),
            infc_origin=ss.State(float),
            
            # Relative states
            rel_sus=ss.State(float, default=1.0),
            rel_trans=ss.State(float, default=1.0),
            
            # Timing states
            ti_infected=ss.State(float),
            ti_susceptible=ss.State(float),
            ti_prepatent=ss.State(float),
            ti_subclinical=ss.State(float),
            ti_acute=ss.State(float),
            ti_seek_trtmnt=ss.State(float),
            ti_chronic=ss.State(float),
            ti