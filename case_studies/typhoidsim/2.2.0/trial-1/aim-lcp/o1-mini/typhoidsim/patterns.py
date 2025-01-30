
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

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Dist):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Integrates with starsim's
    distribution framework.

    Args:
        equation (str): Required; a simple string that defines the pattern
            as a function of var (e.g., "a + var * b").
        pattern_name (str, optional): The name for this class of pattern (e.g., "temporal").
        name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim, optional): The simulation object to use as input to callable parameters.
        module (Module, optional): The module to use as input to callable parameters.
        debug (bool, optional): If True, enable debugging.
        **kwargs: Additional parameters of the pattern (e.g., a=2, b=0).

    **Examples**::

        pattern = ss.Pattern("a + var * b", pars={'a':2, 'b':0})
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
        # Initialize the Dist base class
        super().__init__(
            distname="pattern",
            dist=None,  # Not using a predefined SciPy distribution
            name=name,
            sim=sim,
            module=module,
            debug=debug,
            **kwargs,
        )
        self.equation = equation
        self.pattern_name = pattern_name
        self.validate_equation()
        self.initialize(trace=None, module=module, sim=sim, force=False)
        return

    def validate_equation(self):
        """
        Validate the equation string to ensure it can be evaluated by numexpr.
        This can include basic syntactic checks.
        """
        try:
            test_var = 0
            test_pars = sc.objdict({k: 1 for k in self.pars.keys()})
            ne.evaluate(self.equation, local_dict=test_pars)
        except Exception as e:
            errormsg = f"Invalid equation '{self.equation}': {e}"
            raise ValueError(errormsg)
        return

    def evaluate(self, var):
        """
        Calculate the pattern based on the equation using var and parameters.

        Args:
            var (float or np.ndarray): The independent variable.

        Returns:
            y (float or np.ndarray): The evaluated pattern.
        """
        # Ensure parameters are updated
        self.process_pars(call=True)
        self._pars["var"] = var
        y = ne.evaluate(self.equation, local_dict=self._pars)
        return y

    def rvs(self, var=None):
        """
        Override the rvs method to provide deterministic pattern evaluation.

        Args:
            var (float or np.ndarray): The independent variable.

        Returns:
            y (float or np.ndarray): The evaluated pattern.
        """
        if var is None:
            errormsg = "Pattern rvs requires 'var' as an input argument."
            raise ValueError(errormsg)
        y = self.evaluate(var)
        return y

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data points for plotting or analysis based on the pattern.

        Args:
            vmin (float): The minimum value of the independent variable.
            vmax (float): The maximum value of the independent variable.
            step (float, optional): The step size between data points.

        Returns:
            tuple: Arrays of independent variable (x) and evaluated pattern (y).
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, vmin=0, vmax=128, step=None, fig_kw=None, plot_kw=None):
        """
        Plot the pattern over a specified range.

        Args:
            vmin (float): The minimum value of the independent variable.
            vmax (float): The maximum value of the independent variable.
            step (float, optional): The step size between data points.
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.

        Returns:
            matplotlib.figure.Figure: The generated plot figure.
        """
        plt.figure(**sc.mergedicts({"figsize": (8, 6)}, fig_kw))
        x, y = self.generate_data(vmin=vmin, vmax=vmax, step=step)
        plt.plot(x, y, **sc.mergedicts({"lw": 3, "alpha": 0.8}, plot_kw))
        plt.title(str(self))
        plt.xlabel("var")
        plt.ylabel(f"{self.equation}")
        plt.tight_layout()
        return plt.gcf()


class StateVariable(ss.Arr):
    """ 
    A state variable representing a simulation state.

    Inherits from starsim.Arr, aligning with the new starsim architecture.

    Args:
        name (str): The name of the state variable.
        label (str, optional): A human-readable label for the state variable.
        dtype (class, optional): The dtype to use (default float).
        default (any, optional): The default value; could be a scalar, callable, or distribution.

    **Examples**::

        state_var = ss.StateVariable(name="age", label="Age of Agent", dtype=float, default=30.0)
        state_var[0] = 25.0
    """
    def __init__(self, name=None, label=None, dtype=ss_float, default=None):
        super().__init__(
            name=name,
            label=label,
            dtype=dtype,
            default=default
        )
        return

    def to_df(self):
        """Convert the state variable to a Pandas dataframe."""
        return sc.dataframe({self.name: self.values})
