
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


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    and compatible with starsim v2.2.0.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): flag for debugging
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
        self._pars = None  # Validated and transformed (if necessary) parameters

        # History and random state
        self.trace = None  # The path of this object within the parent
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
            if self.equation:
                pttrnstr = f"y={self.equation}, "
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output: bool = False):
        """Show the state of the object"""
        keys = [
            "pars",
            "equation",
            "ready",
        ]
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
        Numexpr 2.8.5 has stricter checks on allowed operators.
        """
        # Example validation: check for allowed variables and operators
        allowed_vars = {"var"} | set(self.pars.keys())
        tokens = set(ne.NumExpr(self.equation).variables)
        if not tokens.issubset(allowed_vars):
            invalid = tokens - allowed_vars
            raise ValueError(f"Invalid variables in equation: {invalid}")
        # Additional checks can be added here
        pass

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.
        
        Args:
            *args: Positional arguments corresponding to parameter values.
            equation (str, optional): New equation string.
            **kwargs: Keyword arguments for parameter values.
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
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise IndexError(
                            f"Not enough parameter keys to match arguments. "
                            f"Expected at least {i+1}, got {len(parkeys)}."
                        )
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(
        self,
        trace: list = None,
        module: ss.Module = None,
        sim: ss.Sim = None,
        force: bool = False,
    ):
        """Initialize the pattern with simulation and module context."""
        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, "
                f"use force=True if intentional."
            )
            ss.util.warning(msg)

        # Link simulation and module
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)

        # Validate and prepare parameters
        self.validate_equation()
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """Link the simulation object, optionally overwriting existing link."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """Link the module object, optionally overwriting existing link."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        Args:
            var (float or np.ndarray): Independent variable (e.g., time, age).

        Returns:
            np.ndarray: Evaluated pattern values.
        """
        self._pars = sc.objcopy(self.pars)
        self._pars['var'] = var
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except ne.NumExprError as e:
            if self.debug:
                print(f"NumExpr evaluation error: {e}")
            raise
        return result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points by evaluating the pattern equation over a range.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size. Defaults to calculated based on plot granularity.

        Returns:
            tuple: (var_values, y_values)
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        y = self.evaluate(var)
        return var, y

    def plot(
        self,
        data_kw: dict = None,
        fig_kw: dict = None,
        var_name: str = "var",
        y_label: str = None,
    ):
        """Plot the pattern."""
        data_kw = data_kw or {}
        fig_kw = fig_kw or {}
        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, label=self.name or self.pattern_name)
        plt.title(str(self))
        plt.xlabel(var_name)
        plt.ylabel(y_label or self.equation)
        plt.legend()
        plt.grid(True)
        plt.show()
        return


class StateVariable(np.ndarray):
    """
    This class holds an internal state of the system (i.e., module)
    prior to any transformations for output.

    Args:
        module (str, optional): Name of the module.
        name (str, optional): Name of the state variable.
        shape (tuple, optional): Shape of the array.
        dtype (data-type, optional): Desired data-type for the array.
        scale (float, optional): Scaling factor for the state variable.
    """

    def __new__(
        cls,
        module: str = None,
        name: str = None,
        shape: tuple = (0,),
        dtype: type = float,
        scale: float = 1.0,
    ):
        arr = super().__new__(cls, shape, dtype=dtype)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if self.module else ""
        class_name = self.__class__.__name__
        array_repr = super().__repr__()
        return f"{class_name}({modulestr}{self.name}):\n{array_repr}"

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", 1.0)

    def __array_wrap__(self, obj, context=None):
        if obj.shape == ():
            return obj.item()
        return super().__array_wrap__(obj, context)

    def to_df(self):
        """Convert the state variable to a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame({self.name: self * self.scale})


class StateVariables(ss.Dict):
    """
    Container for multiple StateVariable instances, ensuring they belong to the same module.

    Args:
        module (str): Name of the module.
        strict (bool, optional): Enforce strict typing. Defaults to True.
        *args: Initial StateVariable instances or dictionaries.
        **kwargs: Key-value pairs for StateVariable instances.
    """

    def __init__(self, module: str, strict: bool = True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        self._module = module
        # Initialize with provided arguments
        for arg in args:
            self.append(arg)
        for key, value in kwargs.items():
            self.append(value, key=key)
        return

    def append(self, arg, key: str = None):
        """
        Append a StateVariable to the collection.

        Args:
            arg (StateVariable or dict or tuple or list): The state variable to append.
            key (str, optional): Key for the state variable. If not provided, uses the name attribute.
        """
        if isinstance(arg, (list, tuple)):
            if len(arg) >= 2:
                name, data = arg[:2]
                state_variable = StateVariable(
                    module=self._module, name=name, shape=data.shape, dtype=data.dtype
                )
                state_variable[:] = data
            else:
                raise ValueError("List or tuple must have at least two elements: name and data.")
        elif isinstance(arg, dict):
            name = arg.get("name")
            data = arg.get("data")
            scale = arg.get("scale", 1.0)
            state_variable = StateVariable(
                module=self._module, name=name, shape=data.shape, dtype=data.dtype, scale=scale
            )
            state_variable[:] = data
        elif isinstance(arg, StateVariable):
            state_variable = arg
            if state_variable.module != self._module:
                state_variable.module = self._module
        else:
            raise TypeError("Argument must be a StateVariable, dict, list, or tuple.")

        key = key or state_variable.name
        super().append(state_variable, key=key)
        return

    def to_df(self):
        """Convert all state variables to a single pandas DataFrame."""
        import pandas as pd

        data = {var.name: var * var.scale for var in self.values()}
        return pd.DataFrame(data)

    def plot(self):
        """Plot all state variables."""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        for var in self.values():
            plt.plot(var, label=var.name)
        plt.title(f"State Variables for Module: {self._module}")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.show()
        return
