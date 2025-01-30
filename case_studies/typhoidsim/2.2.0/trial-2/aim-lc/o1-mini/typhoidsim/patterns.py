
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern"]  # Removed "StateVariable" since using ss.State or ss.Arr


class Pattern(ss.Dist):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Integrates with starsim's Distribution classes.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern equation, e.g., {'a':2, 'b':0}
    
    **Examples**::
        pattern = ss.Pattern("a + var * b",
                             pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name=None,
        sim=None,
        module=None,
        debug=False,
        **kwargs,
    ):
        # Initialize the base Distribution class
        super().__init__(distname='pattern', pars=kwargs, sim=sim, module=module, debug=debug)

        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)  # The user-defined parameters
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # Precompute to optimize evaluation if needed
        self.validate_equation()

        # Any custom initialization
        self.ready = True
        self.initialized = True
        return

    def validate_equation(self):
        """
        Perform basic validation of the equation string.
        """
        # Optional: Implement checks to ensure the equation is well-formed.
        # For example, check for disallowed characters or operators.
        # Currently not implemented.
        pass

    def evaluate(self, var):
        """
        Evaluate the pattern given the independent variable.
        
        Args:
            var (float or array-like): the independent variable to evaluate the pattern against
        
        Returns:
            float or np.ndarray: the evaluated pattern values
        """
        # Update pars with 'var'
        local_pars = sc.objdict(self.pars)
        local_pars['var'] = var
        # Evaluate the equation using numexpr
        y = ne.evaluate(self.equation, local_dict=local_pars)
        return y

    def make_rvs(self):
        """
        Generate the random variates based on the pattern equation.
        
        Overrides ss.Dist.make_rvs()
        """
        # This method is not directly supported for Pattern.
        # Users should utilize the evaluate method instead.
        raise NotImplementedError("Pattern class does not support make_rvs directly. Use evaluate() instead.")

    def ppf(self, rands):
        """
        Compute the percent-point function (inverse CDF).
        For custom patterns, this might not be applicable.
        """
        raise NotImplementedError("Pattern class does not support ppf()")

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern"""
        fig_kw = sc.mergedicts({'figsize': (8, 6)}, fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data over a range for plotting or analysis
        
        Args:
            vmin (float): minimum value of the independent variable
            vmax (float): maximum value of the independent variable
            step (float): step size for the independent variable
        
        Returns:
            tuple: (var_values, pattern_values)
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        y = self.evaluate(var)
        return var, y


# Removed StateVariable class; instead, use ss.State or ss.Arr directly
# Users should utilize ss.State or ss.Arr for managing state variables within their modules.
