
# FILENAME: starsim/patterns.py
"""
Define classes for spatiotemporal patterns compatible with starsim.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Dist):
    """
    Pattern class compatible with starsim's distribution system. Evaluates a mathematical equation
    as a function of an independent variable (e.g., time, age).

    Args:
        equation (str): required; a simple string that defines the pattern as a function of 'var'
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        module (ss.Module): the module to link with this pattern (optional)
        sim (ss.Sim): the simulation object (optional)
        debug (bool): whether to enable debug mode
        kwargs (dict): additional parameters for the pattern

    Example::

        pattern = ss.Pattern("a + var * b",
                             name="example_pattern",
                             a=2, b=0.5,
                             strict=False)
        result = pattern.evaluate(10)  # Should compute 2 + 10 * 0.5 = 7
    """

    def __init__(self, equation, name=None, module=None, sim=None, debug=False, **kwargs):
        # Initialize the base Dist class without defining a specific distribution type
        super().__init__(
            equation=equation, name=name, module=module, sim=sim, debug=debug, **kwargs
        )
        self.equation = equation
        self.name = name
        self.module = module
        self.sim = sim
        self.debug = debug
        self.ready = False
        self.initialized = False
        self.trace = None
        self._pars = sc.dictobj(kwargs)
        self.initialize()
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern with the simulation and module."""
        super().initialize(trace=trace, module=module, sim=sim, force=force)
        self.validate_equation()
        self.ready = True
        self.initialized = True
        return self

    def validate_equation(self):
        """Validate the mathematical equation."""
        # Basic validation can be done here, such as ensuring 'var' is present
        if 'var' not in self.equation:
            errormsg = f"The equation '{self.equation}' must include the variable 'var'."
            raise ValueError(errormsg)
        return

    def evaluate(self, var):
        """
        Evaluate the pattern based on the independent variable.

        Args:
            var (float/array-like): the independent variable(s) to evaluate the pattern at.

        Returns:
            float/np.ndarray: the evaluated pattern values.
        """
        # Update the 'var' parameter
        self._pars['var'] = var
        # Evaluate the equation using numexpr
        y = ne.evaluate(self.equation, local_dict=self._pars)
        return y

    def make_rvs(self):
        """
        Override the rvs method to produce deterministic results based on the equation.

        Args:
            None

        Returns:
            float/np.ndarray: the evaluated pattern values.
        """
        # Typically, patterns are deterministic; hence, return evaluated values based on 'var'
        if 'var' not in self._pars:
            raise ValueError("Independent variable 'var' not set in pars.")
        var = self._pars['var']
        return self.evaluate(var)

    def plot(self, var_min=0, var_max=100, step=1, fig_kw=None, plot_kw=None):
        """
        Plot the pattern over a specified range of the independent variable.

        Args:
            var_min (float): minimum value of the independent variable
            var_max (float): maximum value of the independent variable
            step (float): step size for the independent variable
            fig_kw (dict): keyword arguments for the figure
            plot_kw (dict): keyword arguments for the plot

        Returns:
            matplotlib.figure.Figure: the figure object
        """
        var = np.arange(var_min, var_max + step, step)
        y = self.evaluate(var)

        fig_kw = sc.mergedicts({}, fig_kw)
        plot_kw = sc.mergedicts({}, plot_kw)

        fig, ax = plt.subplots(**fig_kw)
        ax.plot(var, y, **plot_kw)
        ax.set_xlabel('var')
        ax.set_ylabel(self.name if self.name else 'Pattern')
        if self.name:
            ax.set_title(f'Pattern: {self.name}')
        plt.tight_layout()
        return ss.return_fig(fig)


class StateVariable(ss.FloatArr):
    """
    StateVariable class compatible with starsim's Arr system. Represents a state variable
    within a module.

    Args:
        name (str): the name of the state variable
        dtype (class): the data type of the state variable
        default (any): default value for the state variable
        label (str): human-readable label for the state variable
        module (ss.Module): the module this state variable belongs to (optional)
        sim (ss.Sim): the simulation object (optional)
        kwargs (dict): additional parameters

    Example::

        age = ss.StateVariable(name='age', dtype=float, default=20.0, label='Age of agent')
    """

    def __init__(
        self, name=None, dtype=np.float64, default=0.0, label=None, module=None, sim=None, **kwargs
    ):
        super().__init__(
            name=name,
            dtype=dtype,
            default=default,
            label=label,
            module=module,
            sim=sim,
            **kwargs,
        )
        self.name = name
        self.dtype = dtype
        self.default = default
        self.label = label or name
        self.module = module
        self.sim = sim
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the state variable."""
        super().initialize(trace=trace, module=module, sim=sim, force=force)
        self.ready = True
        self.initialized = True
        return self

    def set(self, uids, new_vals=None):
        """
        Set new values for the state variable.

        Args:
            uids (ss.uids): the UIDs of agents to set
            new_vals (float/array-like, optional): the new values to assign
        """
        return super().set(uids, new_vals=new_vals)

    def to_json(self):
        """ Export to JSON """
        out = dict(
            classname=self.__class__.__name__,
            name=self.name,
            label=self.label,
            dtype=str(self.dtype),
            default=self.default,
            values=self.values.tolist(),
        )
        return out

    def plot_distribution(self, bins=30, fig_kw=None, plot_kw=None):
        """ Plot the distribution of the state variable """
        fig_kw = sc.mergedicts({}, fig_kw)
        plot_kw = sc.mergedicts({}, plot_kw)

        fig, ax = plt.subplots(**fig_kw)
        ax.hist(self.values, bins=bins, **plot_kw)
        ax.set_xlabel(self.label)
        ax.set_ylabel('Count')
        if self.name:
            ax.set_title(f'Distribution of {self.label}')
        plt.tight_layout()
        return ss.return_fig(fig)
