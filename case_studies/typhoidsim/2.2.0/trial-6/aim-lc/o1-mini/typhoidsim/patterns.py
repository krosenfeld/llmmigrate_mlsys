
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

Refactored to maintain compatibility with the updated starsim library,
utilizing the new array-handling classes and distribution system.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Arr):
    """
    Base class for introducing pre-defined spatiotemporal profiles as parameters.
    These patterns can be based on a callable or on data.

    Inherits from starsim.Arr to leverage the new array-handling functionalities.
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name: str = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        dtype=ss.FloatArr,
        **kwargs,
    ):
        """
        Initialize the Pattern with an equation and parameters.

        Args:
            equation (str): A simple string that defines the pattern as a function of 'var'.
                             Example: "a * var + b"
            pattern_name (str, optional): The name for this class of pattern (e.g., "temporal").
            name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
            sim (ss.Sim, optional): The simulation instance for context.
            module (ss.Module, optional): The module instance associated with this pattern.
            debug (bool, optional): Debugging flag.
            dtype (type, optional): Data type for the array. Defaults to ss.FloatArr.
            **kwargs: Additional parameters for the pattern.
        """
        # Initialize as a starsim.Arr object with no initial values
        super().__init__(values=None, dtype=dtype)

        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        self.initialize()
        return

    def __call__(self, var=None):
        """
        Evaluate the pattern based on the provided variable.

        Args:
            var (float or np.ndarray, optional): The independent variable (e.g., time, age).

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        if var is not None:
            pattern = self.evaluate(var)
            self.values = pattern  # Store the evaluated pattern in the Arr structure
        return self.values

    def evaluate(self, var):
        """
        Evaluate the pattern's equation based on the variable 'var'.

        Args:
            var (float or np.ndarray): Independent variable (e.g., time, age).

        Returns:
            np.ndarray: Evaluated pattern values.
        """
        # Copy parameters to avoid modifying the original
        self._pars = sc.cp(self.pars['pars']) if 'pars' in self.pars else sc.objdict()
        self._pars['var'] = var  # Include the independent variable in parameters

        # Evaluate the equation using numexpr for efficiency
        pattern = ne.evaluate(self.equation, local_dict=self._pars)
        return pattern

    def set(self, equation=None, **kwargs):
        """
        Set or update the equation and parameters of the pattern.

        Args:
            equation (str, optional): New equation string.
            **kwargs: New parameters to update.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if kwargs:
            self.pars.update(kwargs)
        self.initialize()
        return

    def validate_equation(self):
        """
        Validate the equation format.

        Raises:
            SyntaxError: If the equation cannot be parsed by numexpr.
        """
        try:
            ne.NumExpr(self.equation)
        except Exception as e:
            raise SyntaxError(f"Invalid equation '{self.equation}': {e}") from e
        return

    def plot(
        self,
        var_range: tuple = None,
        num_points: int = 100,
        fig_kw: dict = None,
        plot_kw: dict = None,
    ):
        """
        Plot the pattern over a specified range of 'var'.

        Args:
            var_range (tuple, optional): (min, max) range of 'var'. If None, defaults to (0, 1).
            num_points (int, optional): Number of points to plot. Defaults to 100.
            fig_kw (dict, optional): Matplotlib figure keyword arguments.
            plot_kw (dict, optional): Matplotlib plot keyword arguments.
        """
        if var_range is None:
            var_min = 0
            var_max = 1
        else:
            var_min, var_max = var_range

        var = np.linspace(var_min, var_max, num_points)
        y = self.evaluate(var)

        plt.figure(**sc.mergedicts({"figsize": (8, 6)}, fig_kw))
        plt.plot(var, y, **sc.mergedicts({"label": self.name}, plot_kw))
        plt.xlabel("var")
        plt.ylabel("Pattern")
        plt.title(self.name if self.name else "Pattern")
        plt.legend()
        plt.show()
        return


class StateVariable(ss.State):
    """
    Represents an internal state variable within a module.

    Inherits from starsim.State to leverage the new state-handling functionalities.
    """

    def __init__(
        self,
        name: str,
        dtype=ss.FloatArr,
        default=None,
        label: str = None,
        skip_init: bool = False,
        people: ss.People = None,
        **kwargs,
    ):
        """
        Initialize the StateVariable.

        Args:
            name (str): The name of the state variable.
            dtype (type, optional): Data type for the state. Defaults to ss.FloatArr.
            default (any, optional): Default value or function for initializing the state.
            label (str, optional): Human-readable label for the state.
            skip_init (bool, optional): Whether to skip initialization with the People object.
            people (ss.People, optional): People object associated with this state.
            **kwargs: Additional parameters for the state.
        """
        super().__init__(
            name=name,
            dtype=dtype,
            default=default,
            label=label,
            skip_init=skip_init,
            people=people,
            **kwargs,
        )
        return

    def evaluate(self, uids):
        """
        Evaluate the state variable based on certain criteria or computations.

        Args:
            uids (ss.uids): Unique IDs of agents to evaluate.

        Returns:
            np.ndarray: Evaluated state values for the given UIDs.
        """
        # Example: A linear relationship
        # This can be customized based on specific requirements
        if self.name == "linear_state":
            a = self.pars.get("a", 1.0)
            b = self.pars.get("b", 0.0)
            var = self.sim.t.now("year")  # Example variable: current simulation year
            self.values[uids] = a * var + b
        return self.values[uids]

    def plot(
        self,
        time_var: np.ndarray = None,
        fig_kw: dict = None,
        plot_kw: dict = None,
    ):
        """
        Plot the state variable over time.

        Args:
            time_var (np.ndarray, optional): Array of time points corresponding to the state.
            fig_kw (dict, optional): Matplotlib figure keyword arguments.
            plot_kw (dict, optional): Matplotlib plot keyword arguments.
        """
        if time_var is None:
            time_var = self.sim.t.timevec

        plt.figure(**sc.mergedicts({"figsize": (8, 6)}, fig_kw))
        plt.plot(time_var, self.values, **sc.mergedicts({"label": self.label or self.name}, plot_kw))
        plt.xlabel("Time")
        plt.ylabel(self.label or self.name)
        plt.title(self.name)
        plt.legend()
        plt.show()
        return
