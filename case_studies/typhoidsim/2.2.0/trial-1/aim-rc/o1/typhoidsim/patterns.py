Below is a refactored version of your code to ensure compatibility with the starsim library. References to “typhoidsim” have been removed, a simple default has been added in place of tyd.default_plot_granularity, and references to “typ” have been changed to “ss.” The overall structure and functionality of the code remain otherwise unchanged.

--------------------------------------------------------------------------------

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


# A simple default for data granularity if none is provided
DEFAULT_PLOT_GRANULARITY = 100


class Pattern:
    """
    Base class for evaluating a function (i.e. an equation) as a function
    of an independent variable (e.g., "var" for age, time, or agent-specific
    space). Uses numexpr for fast evaluation of the expression.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of “var”.
        pattern_name (str): optional label for this pattern (e.g. "temporal").
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure").
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters.
        module (Module): usually determined on initialization; the module to use as input to callable parameters.
        debug (bool): for verbose display and debugging.
        kwargs (dict): parameters to be used in the equation.

    Examples:
        pattern = Pattern("a + var * b", pars={'a':2, 'b': 0})
        res = pattern(var)  # Evaluate the pattern at variable “var”
    """

    def __init__(
        self,
        equation,
        pattern_name=None,
        name=None,
        sim=None,
        module=None,
        debug=False,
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

        # Additional attributes for potential logging/history
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False

        # Validate the equation and initialize
        self.validate_equation()
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrn_str = f"y={self.equation}, " if self.equation is not None else ""
        string = f"ss.{classname}({tracestr}, {pttrn_str}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """
        Alias to self.evaluate(var): evaluate pattern at the specified var.
        If var is None, returns None without raising an error.
        """
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output=False):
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
        Basic checks on the equation syntax could be added here if needed.
        Currently a placeholder to unify style with the rest of starsim.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.

        Args:
            args: direct parameter values, if used carefully.
            equation (str): new equation to define the pattern.
            kwargs: new or updated parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Initialize the pattern instance. Typically checks environment
        variables from the module/sim if needed, but here just sets some flags.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if re-initialization is intended."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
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
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, age, or any other dimension.
        It may be scalar or array-like.
        """
        # Copy parameters into a local dictionary for numexpr
        self._pars = sc.cp(self.pars.get("pars", {}))
        self._pars["var"] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate discrete data from the pattern for plotting or analysis.

        Args:
            vmin (float): minimum domain value for var (default 0)
            vmax (float): maximum domain value for var (default 128)
            step (float): step size; if None, chosen based on DEFAULT_PLOT_GRANULARITY
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Quick utility to plot the pattern function over a chosen domain."""
        dkw = sc.mergedicts(data_kw)
        fkw = sc.mergedicts(fig_kw)

        plt.figure(**fkw)
        x, y = self.generate_data(**dkw)
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return


class StateVariable(np.ndarray):
    """
    This class is analogous to "Result" in some contexts, but can represent
    an internal state variable of a system or model, not necessarily an output
    that's directly saved or plotted.

    Example usage:
        arr = StateVariable(name='some_state', shape=(10,), dtype=float)
        arr[0] = 3.14
        print(arr)
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, obj, **kwargs):
        """
        Keep track of shape changes. If the shape becomes scalar, return
        the raw scalar rather than the array wrapper to avoid confusion.
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Optional convenience method to convert to a DataFrame."""
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    Container for multiple StateVariable objects, similar to how
    "ss.Results" or "ss.ndict" can store many result arrays.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Append either:
          (1) a StateVariable object, or
          (2) a tuple, list, or dict from which we build a StateVariable.
        """
        if isinstance(arg, (list, tuple)):
            # e.g. (name, shape, dtype, scale)
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            # e.g. dict(name='foo', shape=(10,), dtype=float)
            state_variable = StateVariable(self._module, **arg)
        else:
            state_variable = arg

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert all stored StateVariables into a single Pandas DataFrame.
        Not implemented here by default; can be extended as needed.
        """
        # Example skeleton:
        # dfs = []
        # for k,sv in self.items():
        #     df = sv.to_df()
        #     dfs.append(df)
        # merged = sc.mergedata(dfs, how='outer')
        # return merged
        return None

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Optional method for convenience plotting of all or selected
        state variables, e.g. one subplot per variable.
        """
        pass

#
# Additional placeholders for advanced equation-based classes:
#
# class Equation:
#     ... # purely example
#
# class Linear(Equation):
#     ... # example
#
# etc.
#
# You can define more specialized classes for specialized functional forms
# in your codebase (e.g. linear, logistic, piecewise, etc.) that build
# on the general Pattern class if needed.
# 
# The main points are to keep the eqn in a string, parse the eqn with
# numexpr, and pass any parameters or variables you need in a dict.