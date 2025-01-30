
# FILENAME: starsim/distributions.py
"""
Define random-number-safe distributions, including PatternDist for deterministic patterns.
"""
import numpy as np
import numexpr as ne
import sciris as sc
import starsim as ss
from numbers import Number
import pandas as pd

__all__ = ['Dist', 'PatternDist', 'random', 'uniform', 'normal', 'lognorm_ex', 'lognorm_im', 'expon', 'poisson', 'nbinom',
           'weibull', 'gamma', 'constant', 'randint', 'rand_raw', 'bernoulli', 'choice', 'histogram', 'multi_random']


class Dist:
    # ... existing Dist class code ...
    # [Omitted for brevity; assume it is as defined in starsim/distributions.py]

    
class PatternDist(Dist):
    """
    A distribution defined by a deterministic equation as a function of a variable (e.g., time, age).
    
    Args:
        equation (str): A string representing the mathematical equation, using 'var' as the independent variable.
        name (str): The name for this specific pattern (e.g., "seasonal_modulation_exposure").
        module (Module): The parent module that this pattern is associated with.
        sim (Sim): The simulation instance.
        debug (bool): If True, enables debug mode.
        **kwargs: Additional parameters required by the equation.
    
    **Examples**::
    
        # Create a seasonal pattern for exposure
        seasonal_pattern = ss.PatternDist(
            equation="a + b * np.sin(2 * np.pi * var / 365)",
            name="seasonal_exposure",
            a=1.0,
            b=0.5
        )
    """
    def __init__(self, equation, name=None, module=None, sim=None, debug=False, **kwargs):
        super().__init__(distname='pattern_dist', name=name, module=module, sim=sim, debug=debug, **kwargs)
        self.equation = equation
        self.validate_equation()
        return
    
    def validate_equation(self):
        """
        Validate the mathematical equation to ensure it can be evaluated.
        """
        # Basic validation to check if 'var' is in the equation
        if 'var' not in self.equation:
            errormsg = "Equation must contain the variable 'var' (e.g., 'a + b * var')."
            raise ValueError(errormsg)
        return
    
    def evaluate(self, var):
        """
        Evaluate the equation with the given variable.
        
        Args:
            var (float or array-like): The independent variable(s) for evaluation.
        
        Returns:
            float or np.ndarray: The result of the equation.
        """
        local_dict = {**self.pars, 'var': var}
        return ne.evaluate(self.equation, local_dict=local_dict)
    
    def rvs(self, var):
        """
        Generate deterministic values based on the equation and the provided variable.
        Overrides the random variate generation to provide deterministic outputs.
        
        Args:
            var (float or array-like): The independent variable(s) for evaluation.
        
        Returns:
            float or np.ndarray: The result of the equation.
        """
        return self.evaluate(var)
    
    def to_json(self):
        """
        Return a dictionary representation of the PatternDist.
        """
        out = super().to_json()
        out.update(
            equation=self.equation,
            type='PatternDist'
        )
        return out
    
    def plot(self, var_range, num_points=1000, **kwargs):
        """
        Plot the pattern over a specified range of the independent variable.
        
        Args:
            var_range (tuple): A tuple specifying the (min, max) range of 'var'.
            num_points (int): Number of points to plot within the range.
            **kwargs: Additional keyword arguments passed to matplotlib's plot function.
        
        **Example**::
    
            seasonal_pattern.plot(var_range=(0, 365), num_points=365, color='blue')
        """
        var_values = np.linspace(var_range[0], var_range[1], num_points)
        y_values = self.evaluate(var_values)
        plt.figure(**kwargs.get('fig_kw', {}))
        plt.plot(var_values, y_values, **kwargs.get('plot_kw', {}))
        plt.xlabel('var')
        plt.ylabel(self.name or 'Pattern')
        plt.title(self.name or 'Pattern Distribution')
        plt.grid(True)
        return plt.gca()
