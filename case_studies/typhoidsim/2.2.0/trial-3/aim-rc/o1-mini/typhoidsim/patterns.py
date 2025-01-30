
"""
Define pattern-handling classes compatible with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable"]


class StateVariable(ss.FloatArr):
    """
    A class representing a state variable that follows a predefined pattern.
    
    Inherits from starsim.FloatArr to maintain compatibility with starsim's array system.

    Args:
        name (str): The name of the state variable.
        label (str): The human-readable label for the state variable.
        pattern (Pattern): The pattern instance defining the state variable's value over the independent variable.
    """
    def __init__(self, name=None, label=None, pattern=None, **kwargs):
        super().__init__(name=name, label=label, **kwargs)
        self.pattern = pattern
        return

    def update_values(self, var):
        """
        Update the state variable's values based on the pattern and the independent variable.

        Args:
            var (float or array-like): The independent variable (e.g., time, age).
        """
        if self.pattern is not None:
            self.values = self.pattern.evaluate(var)
        return


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'.

    This class integrates with starsim's system, allowing Patterns to be used
    within modules to update state variables based on equations.

    Args:
        equation (str): Required; defines the pattern as a function of 'var'.
        pattern_name (str): Name for this class of pattern (e.g. "temporal").
        name (str): Name for this particular pattern (e.g. "seasonal_modulation_exposure").
        sim (ss.Sim): The simulation instance.
        module (ss.Module): The parent module using this pattern.
        debug (bool): If True, enable debug messages.
        **kwargs: Additional parameters for the equation.

    **Examples**::

        pattern = ss.Pattern("a + var * b", pars={'a':2, 'b':0})
        y_values = pattern(t)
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
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)  # User-defined parameters
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # Initialization state
        self.trace = None  # Path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object"""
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
        """Perform basic checks that the equation is well-formed using numexpr."""
        # This can be expanded with more rigorous checks
        try:
            ne.NumExpr(self.equation)
        except Exception as e:
            raise ValueError(f"Invalid equation '{self.equation}': {e}") from e

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            equation (str, optional): The new equation.
            *args: Positional arguments to set parameters based on current pars keys.
            **kwargs: Keyword arguments to set parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise ValueError(f"Too many positional arguments: expected {len(parkeys)}, got {len(args)}")
        if kwargs:
            self.pars.update(**kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern."""
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.validate_equation()
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting an existing one if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Shortcut for linking the module."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern's equation using numexpr over the independent variable.

        Args:
            var (float or array-like): The independent variable (e.g., time, age).

        Returns:
            numpy.ndarray: The evaluated pattern values.
        """
        # Prepare local dictionary with parameters and independent variable
        local_dict = sc.objdict()
        for key, val in self.pars.items():
            if isinstance(val, ss.Dist):
                # Assume that these are callable or have a method to get values
                local_dict[key] = val.rvs(len(var)) if hasattr(val, 'rvs') else val
            else:
                local_dict[key] = val
        local_dict['var'] = var
        try:
            y = ne.evaluate(self.equation, local_dict=local_dict)
        except Exception as e:
            raise ValueError(f"Error evaluating equation '{self.equation}': {e}") from e
        return y

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting the pattern.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size of the independent variable.

        Returns:
            tuple: (var, y) arrays.
        """
        if step is None:
            step = float(vmax - vmin) / (self.sim.pars.dur if hasattr(self.sim.pars, 'dur') else 100)

        var = np.arange(vmin, vmax + step, step)
        y = self.evaluate(var)

        return var, y

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern.

        Args:
            data_kw (dict, optional): Keyword arguments for generate_data.
            fig_kw (dict, optional): Keyword arguments for the figure.
            var_name (str, optional): Label for the independent variable axis.

        Returns:
            matplotlib.figure.Figure: The figure object.
        """
        fig_kw = sc.mergedicts({}, fig_kw)
        fig, ax = plt.subplots(**fig_kw)
        var, y = self.generate_data(**sc.mergedicts({}, data_kw))
        ax.plot(var, y, label=self.name or self.pattern_name)
        ax.set_title(str(self))
        ax.set_xlabel(var_name or "var")
        ax.set_ylabel("y")
        ax.legend()
        plt.show()
        return fig


class Linear(Pattern):
    """
    A linear pattern following y = a * var + b

    Args:
        a (float): Slope of the linear equation.
        b (float): Intercept of the linear equation.
        name (str): Name for this pattern.
        label (str): Human-readable label for the pattern.
        sim (ss.Sim): The simulation instance.
        module (ss.Module): The parent module using this pattern.
        debug (bool): If True, enable debug messages.
    """

    def __init__(self, a=1.0, b=0.0, name=None, label=None, sim=None, module=None, debug=False, **kwargs):
        equation = "a * var + b"
        pars = {'a': a, 'b': b}
        super().__init__(
            equation=equation,
            pattern_name="linear",
            name=name,
            pars=pars,
            sim=sim,
            module=module,
            debug=debug,
            **kwargs,
        )
        self.validate_equation()
        return
