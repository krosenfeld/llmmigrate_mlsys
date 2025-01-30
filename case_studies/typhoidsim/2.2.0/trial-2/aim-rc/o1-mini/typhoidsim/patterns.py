
FILENAME: starsim/patterns.py
'''python
"""
Define pattern handling classes for spatiotemporal profiles.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ['Pattern', 'StateVariable']

class Pattern(ss.Dist):
    """
    A pattern that evaluates an equation as a function of an independent variable.

    Inherits from `ss.Dist` to leverage the distribution infrastructure within `starsim`.

    Args:
        equation (str): A NumExpr-compatible string defining the pattern as a function of 'var'.
        name (str): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        seed (int, optional): The random seed for the distribution (default: None).
        **kwargs: Additional parameters for the distribution.
    
    **Examples**::
        pattern = ss.Pattern(
            equation="a + var * b",
            name="linear_pattern",
            a=2,
            b=0.5
        )
        result = pattern(var=10)  # Evaluates to 2 + 10 * 0.5 = 7
    """

    def __init__(self, equation, name=None, seed=None, **kwargs):
        # Initialize as a Distribution with a constant distribution
        super().__init__(distname='constant', v=0, name=name, seed=seed, **kwargs)
        self.equation = equation
        self.validate_equation()
        return

    def validate_equation(self):
        """
        Validate the equation for proper NumExpr syntax.
        """
        try:
            # Attempt to compile the equation to ensure it's valid
            ne.NumExpr(self.equation)
        except Exception as e:
            errormsg = f"Invalid equation '{self.equation}': {e}"
            raise ValueError(errormsg)
        return

    def make_rvs(self):
        """
        Generate values based on the equation and parameters.

        Args:
            var (float or np.ndarray): The independent variable(s) for the equation.

        Returns:
            np.ndarray: The result of evaluating the equation.
        """
        var = self._pars.get('var', 0)  # Default to 0 if not provided
        local_dict = dict(self._pars)
        local_dict['var'] = var
        try:
            rvs = ne.evaluate(self.equation, local_dict=local_dict)
        except Exception as e:
            errormsg = f"Error evaluating equation '{self.equation}': {e}"
            raise ValueError(errormsg)
        return rvs

    def rvs(self, n=1, var=None):
        """
        Override the `rvs` method to evaluate the equation with the provided 'var'.

        Args:
            n (int): Number of variates to generate (unused in this context).
            var (float or np.ndarray): The independent variable(s) for the equation.

        Returns:
            np.ndarray: The result of evaluating the equation.
        """
        if var is None:
            errormsg = "The 'var' parameter must be provided to evaluate the pattern."
            raise ValueError(errormsg)
        self.set(var=var)
        return self.make_rvs()

class StateVariable(ss.BaseArr):
    """
    Represents an internal state variable within a module.

    Inherits from `ss.BaseArr` to integrate with `starsim`'s state handling system.

    Args:
        name (str): The name of the state variable.
        default (any): The default value for the state variable.
        dtype (class): The data type of the state variable.
        label (str): A human-readable label for the state variable.
    
    **Examples**::
        # Define a state variable for tracking infection status
        infected = ss.StateVariable(name='infected', default=False, dtype=bool, label='Infected Status')
    """

    def __init__(self, name=None, default=None, dtype=float, label=None):
        super().__init__(values=default, dtype=dtype)
        self.name = name
        self.label = label or name
        return

    def set_value(self, index, value):
        """
        Set the value of the state variable at a specific index.

        Args:
            index (int or slice or array-like): The index or indices where the value should be set.
            value (any): The value to set.
        """
        self.values[index] = value
        return

    def get_value(self, index):
        """
        Get the value of the state variable at a specific index.

        Args:
            index (int or slice or array-like): The index or indices to retrieve.

        Returns:
            any: The value(s) at the specified index/indices.
        """
        return self.values[index]
    
    def to_json(self):
        """Export the state variable to JSON."""
        out = super().to_json()
        out.update(
            name = self.name,
            label = self.label,
        )
        return out

    def plot(self, *args, **kwargs):
        """Plot the state variable."""
        fig, ax = plt.subplots()
        ax.plot(self.values, *args, **kwargs)
        ax.set_title(f"{self.label}")
        ax.set_xlabel("Index")
        ax.set_ylabel(self.label)
        plt.show()
        return fig
'''
    FILENAME: starsim/states.py
    '''python
     """
    Define additional state-handling classes if needed.
    """
    import numpy as np
    import sciris as sc
    import starsim as ss
    
    __all__ = ['StateVariable']
    
    # The StateVariable class is already defined in patterns.py, so this file can remain empty
    # or be used for future state-related classes.
    
    '''
