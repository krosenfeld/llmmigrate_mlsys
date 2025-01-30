
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

Refactored to work with starsim v2.2.0
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    and expanded for additional functionality.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): if True, enable debug mode
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = Pattern("a + var * b",
                          pars={'a': 2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation: str,
        pattern_name: str = None,
        name: str = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # History and random state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self) -> str:
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        pattern = self.evaluate(var) if var is not None else None
        return pattern

    def disp(self) -> str:
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output: bool = False):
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
        """
        Perform basic checks to ensure the equation is well-formed.
        Numexpr has stricter checks on operators in v2.2.0.
        """
        try:
            # Attempt to compile the expression to catch syntax errors
            _ = ne.NumExpr(self.equation)
        except ne.NumExprError as e:
            raise ValueError(f"Invalid equation '{self.equation}': {e}")

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both "
                    f"(args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i >= len(parkeys):
                        raise IndexError(
                            f"Not enough parameter keys to assign arg {i}: {arg}"
                        )
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
            # If parameter processing is needed, uncomment the following line
            # self.process_pars(call=False)
        return

    def initialize(
        self,
        trace: str = None,
        module: ss.Module = None,
        sim: ss.Sim = None,
        force: bool = False,
    ):
        """Initialize the Pattern object."""
        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, "
                f"use force=True if intentional"
            )
            ss.logger.warning(msg)  # Updated to use starsim's logger
            return self

        # Link sim and module, allowing overwriting if necessary
        self.link_sim(sim, overwrite=True)
        self.link_module(module, overwrite=True)

        # Validate the equation
        self.validate_equation()

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """Link the sim, optionally overwriting an existing one."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """Link the module, optionally overwriting an existing one."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        Args:
            var (float or np.ndarray): Independent variable (e.g., time, age)

        Returns:
            np.ndarray: Evaluated pattern values
        """
        if 'pars' not in self.pars:
            raise KeyError("Parameter 'pars' is required in self.pars")

        # Deep copy to prevent side effects
        self._pars = sc.cp(self.pars['pars'])
        self._pars['var'] = var

        # Evaluate the equation using numexpr
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except Exception as e:
            raise ValueError(f"Error evaluating equation '{self.equation}': {e}")

        return result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data for plotting or analysis.

        Args:
            vmin (float): Minimum value of the independent variable
            vmax (float): Maximum value of the independent variable
            step (float, optional): Step size; if None, calculated based on default granularity

        Returns:
            tuple: (var_values, pattern_values)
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
        var_name: str = "var",
        ax: pl.Axes = None,
    ):
        """
        Plot the pattern.

        Args:
            data_kw (dict, optional): Keyword arguments for generate_data
            fig_kw (dict, optional): Keyword arguments for plt.figure
            var_name (str, optional): Label for the independent variable axis
            ax (matplotlib.axes.Axes, optional): Existing axes to plot on

        Returns:
            matplotlib.axes.Axes: The axes with the plot
        """
        data_kw = data_kw or {}
        fig_kw = fig_kw or {}
        fig = pl.figure(**fig_kw)
        if ax is None:
            ax = fig.add_subplot(1, 1, 1)

        x, y = self.generate_data(**data_kw)
        ax.plot(x, y, label=self.name or self.pattern_name)
        ax.set_title(str(self))
        ax.set_xlabel(var_name)
        ax.set_ylabel(f"{self.equation}")
        ax.legend()
        pl.show()

        return ax


class StateVariable(np.ndarray):
    """
    Represents an internal state variable of the system/module.

    This class is identical to Results but is named more generically
    to improve code readability and flexibility.

    Attributes:
        name (str): Name of the state variable
        module (str): Name of the module this variable belongs to
        scale (float, optional): Scaling factor for the variable
    """

    def __new__(
        cls,
        module: str = None,
        name: str = None,
        shape: tuple = (0,),
        dtype: type = float,
        scale: float = None,
    ):
        obj = np.zeros(shape=shape, dtype=dtype).view(cls)
        obj.name = name
        obj.module = module
        obj.scale = scale
        return obj

    def __repr__(self) -> str:
        modulestr = f"{self.module}." if self.module else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(cls_name, "")
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, obj, context=None):
        if obj.shape == ():
            return obj.item()
        else:
            return super().__array_wrap__(obj, context)

    def to_df(self):
        """Convert the StateVariable to a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame({self.name: self})


class StateVariables(ss.NDict):
    """
    Container for multiple StateVariable instances, ensuring they belong
    to the same module.

    Inherits from starsim's NDict to leverage enhanced dictionary functionalities.
    """

    def __init__(self, module: str, strict: bool = True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        self._module = module if isinstance(module, str) else getattr(module, 'name', 'unknown')
        return

    def append(self, arg, key: str = None):
        """
        Append a StateVariable to the container.

        Args:
            arg (StateVariable or dict or list/tuple): The state variable to append
            key (str, optional): Key under which to store the state variable
        """
        if isinstance(arg, (list, tuple)):
            if len(arg) < 2:
                raise ValueError("List or tuple must have at least module and name.")
            name = arg[1]
            state_variable = StateVariable(
                module=self._module, name=name, shape=arg[2] if len(arg) > 2 else None
            )
        elif isinstance(arg, dict):
            name = arg.get('name')
            state_variable = StateVariable(
                module=self._module, name=name, **arg
            )
        elif isinstance(arg, StateVariable):
            state_variable = arg
            if state_variable.module != self._module:
                state_variable.module = self._module
        else:
            raise TypeError("Unsupported type for appending to StateVariables.")

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """Convert all StateVariables to a single pandas DataFrame."""
        import pandas as pd

        data = {sv.name: sv for sv in self.values()}
        return pd.DataFrame(data)

    def __repr__(self) -> str:
        return super().__repr__()

    def plot(self, **plot_kwargs):
        """
        Plot all StateVariables.

        Args:
            plot_kwargs: Additional keyword arguments passed to the plotting function
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(**plot_kwargs)
        for sv in self.values():
            ax.plot(sv, label=sv.name)
        ax.set_title(f"State Variables for Module: {self._module}")
        ax.set_xlabel("Index")
        ax.set_ylabel("Value")
        ax.legend()
        plt.show()
        return ax

