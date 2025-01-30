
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
    variable like age or time, or 'agent-space'. Extends starsim's Dist class
    to allow custom equation-based patterns.

    Args:
        equation (str): Required. A simple string that defines the pattern
            as a function of 'var'. Example: "a + var * b"
        pattern_name (str, optional): The name for this class of pattern (e.g., "temporal").
        name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim, optional): The simulation instance, usually set during initialization.
        module (Module, optional): The module instance associated with this pattern.
        debug (bool, optional): If True, enables debug mode.
        **kwargs: Additional parameters for the pattern.

    **Examples**::
        pattern = ss.Pattern("a + var * b", pars={'a': 2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name: str = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(
            dist=None,
            distname=pattern_name,
            name=name,
            pars=kwargs,
            sim=sim,
            module=module,
        )
        self.equation = equation
        self.debug = debug
        self.trace = None
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of the Pattern object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is None:
            raise ValueError("Cannot evaluate Pattern without a variable.")
        return self.evaluate(var)

    def disp(self):
        """Return a full display of the Pattern object."""
        return sc.pr(self)

    def show_state(self, output: bool = False):
        """Show the current state of the Pattern object."""
        keys = ["pars", "equation", "ready"]
        data = {key: getattr(self, key) for key in keys}
        s = f"{self}"
        for key, val in data.items():
            s += f"\n{key:9s} = {val}"
        if output:
            return data
        else:
            print(s)
            return

    def validate_equation(self):
        """
        Validate the equation string to ensure it's well-formed.
        This can include syntax checks or ensuring only allowed variables/operators are used.
        """
        # TODO: Implement basic equation validation
        pass

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            *args: Positional arguments corresponding to parameters.
            equation (str, optional): New equation string.
            **kwargs: Named parameters to update.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                raise ValueError(
                    "You can supply args or kwargs, but not both (args={}, kwargs={}).".format(
                        len(args), len(kwargs)
                    )
                )
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise ValueError(
                            f"Too many positional arguments provided. Expected {len(parkeys)}, got {len(args)}."
                        )
        if kwargs:
            self.pars.update(kwargs)
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the given domain.

        Args:
            var (float or array-like): The independent variable (e.g., time, age).

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        self._pars = sc.cp(self.pars)
        self._pars["var"] = var
        self.values = ne.evaluate(self.equation, local_dict=self._pars)
        return self.values

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points for plotting the pattern.

        Args:
            vmin (float, optional): The minimum value of the independent variable.
            vmax (float, optional): The maximum value of the independent variable.
            step (float, optional): The step size between data points.

        Returns:
            tuple: Arrays of (var, pattern values).
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(
        self,
        data_kw: dict = None,
        fig_kw: dict = None,
        var_name: str = None,
    ):
        """
        Plot the pattern.

        Args:
            data_kw (dict, optional): Additional keyword arguments for data generation.
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            var_name (str, optional): Label for the independent variable axis.
        
        Returns:
            matplotlib.figure.Figure: The generated plot.
        """
        fig = plt.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return fig


class StateVariable(ss.Arr):
    """
    Generic state variable class, similar to ss.Result.
    Holds the internal state for a module, before any transformations.

    Args:
        name (str, optional): The name of the state variable.
        module (str, optional): The name of the module associated with this state variable.
        dtype (type, optional): The data type of the state variable.
        shape (int or tuple, optional): The shape of the state variable array.
        scale (bool, optional): Whether the state variable scales with population size.
        values (array-like, optional): Initial values for the state variable.
        **kwargs: Additional parameters.
    """

    def __init__(
        self,
        name: str = None,
        module: str = None,
        dtype=None,
        shape=None,
        scale: bool = True,
        values=None,
        **kwargs,
    ):
        super().__init__(
            values=values,
            name=name,
            module=module,
            dtype=dtype,
            shape=shape,
            scale=scale,
            **kwargs,
        )
        return
