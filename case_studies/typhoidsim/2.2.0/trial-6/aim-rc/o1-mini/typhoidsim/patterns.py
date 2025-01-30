
# FILENAME: starsim/custom_patterns.py

"""
Define classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
are based on callable equations or data.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Dist):
    """
    Class for evaluating a user-defined equation as a function of an independent variable like age or time.

    This class integrates with Starsim's distribution framework, allowing arbitrary equation-based patterns.

    Args:
        equation (str): A string defining the equation as a function of 'var'. E.g., "a + var * b"
        name (str): The name of this pattern (e.g., "seasonal_modulation_exposure")
        pars (dict): Parameters to be used in the equation. Must include all variables used in the equation besides 'var'.
        sim (Sim): The simulation object (optional; handled automatically)
        module (Module): The module that uses this pattern (optional; handled automatically)
        debug (bool): Whether to enable debug mode
        **kwargs: Additional parameters passed to the equation

    **Examples**::

        pattern = ss.Pattern("a + var * b", pars={'a':2, 'b':3})
        y = pattern(var=5)  # Evaluates to 2 + 5*3 = 17
    """

    def __init__(self, equation, name=None, pars=None, sim=None, module=None, debug=False, **kwargs):
        # Initialize the base Dist class without setting a standard distribution. Use a custom type.
        super().__init__(distname='pattern', **kwargs)

        # Store additional attributes
        self.equation = equation
        self.name = name
        self.module = module
        self.sim = sim
        self.debug = debug
        
        # Initialize parameters
        self.pars = sc.objdict(pars) if pars is not None else sc.objdict()
        self.pars.update(kwargs)  # Allow passing parameters either as 'pars' dict or as kwargs

        # Validate the equation
        self.validate_equation()

        # Precompute any required structures (optional)
        return

    def validate_equation(self):
        """
        Validate that the equation is well-formed, contains 'var', and only allowed variables.
        """
        if 'var' not in self.equation:
            raise ValueError("Pattern equation must contain the variable 'var'")
        
        # Optionally, perform more validation on allowed operations, etc.
        return

    def evaluate(self, var):
        """
        Evaluate the equation using numexpr with given 'var'.

        Args:
            var (float or array-like): The independent variable

        Returns:
            y (float or array-like): The evaluated pattern
        """
        # Prepare the local dictionary for numexpr
        local_dict = {'var': var}
        local_dict.update(self.pars)

        # Safely evaluate the expression using numexpr
        y = ne.evaluate(self.equation, local_dict=local_dict)
        return y

    def rvs(self, var):
        """
        Generate 'random' variates based on the pattern equation.

        Args:
            var (float or array-like): The independent variable

        Returns:
            y (float or array-like): The evaluated pattern
        """
        # Since Pattern is deterministic based on 'var', rvs simply evaluates the equation
        return self.evaluate(var)

    def ppf(self, rands):
        """
        In Pattern, ppf is not meaningful. This method raises NotImplementedError.

        Args:
            rands (float or array-like): Random numbers

        Raises:
            NotImplementedError: Always, since ppf is not applicable for Pattern distributions.
        """
        raise NotImplementedError("ppf is not implemented for Pattern distributions.")

    def plot(self, var_range=(0, 10), num_points=1000, fig_kw=None, plot_kw=None, **kwargs):
        """
        Plot the pattern equation over a specified range of 'var'.

        Args:
            var_range (tuple): The range (min, max) of 'var' to plot
            num_points (int): Number of points to plot
            fig_kw (dict): Keyword arguments for the figure
            plot_kw (dict): Keyword arguments for the plot
            **kwargs: Additional arguments passed to plt.plot
        """
        fig_kw = sc.mergedicts({}, fig_kw)
        plot_kw = sc.mergedicts({}, plot_kw)
        plt.figure(**fig_kw)
        
        var = np.linspace(var_range[0], var_range[1], num_points)
        y = self.evaluate(var)
        plt.plot(var, y, **plot_kw, **kwargs)
        plt.title(f"Pattern: {self.name}")
        plt.xlabel("var")
        plt.ylabel("y")
        plt.grid(True)
    
        return plt.gcf()


class StateVariable(ss.BaseArr):
    """
    Class representing an internal state variable of a module in Starsim.

    Integrates with Starsim's state management by being array-like and inheriting from BaseArr.

    Args:
        name (str): The name of this state variable (e.g., "infection_status")
        dtype (type): The data type of the array (e.g., float, int, bool)
        default (any): The default value for new agents
        label (str): The human-readable label for the state variable
        skip_init (bool): Whether to skip initialization with the People object (rarely used)
        **kwargs: Additional parameters passed to BaseArr
    """

    def __init__(self, name=None, dtype=float, default=0.0, label=None, skip_init=False, *args, **kwargs):
        super().__init__(values=default, dtype=dtype, *args, **kwargs)
        self.name = name
        self.label = label if label else name
        self.dtype = dtype
        # Additional attributes can be added as needed
        return

    def __repr__(self):
        arr_str = np.array2string(self.values, max_line_width=200)
        if self.name:
            string = f'<StateVariable "{str(self.name)}", len={len(self)}, {arr_str}>'
        else:
            string = f'<StateVariable, len={len(self)}, {arr_str}>'
        return string

    def __str__(self):
        return self.__repr__()
