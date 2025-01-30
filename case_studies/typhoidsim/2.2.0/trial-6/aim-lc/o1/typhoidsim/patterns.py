""" 
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

Refactored to maintain compatibility with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable"]

# If you previously relied on typhoidsim.defaults.default_plot_granularity,
# define a simple default value here to maintain code functionality.
DEFAULT_PLOT_GRANULARITY = 100


class Pattern:
    """
    Base class for evaluating a function of an independent variable (like age
    or time). Conceptually similar to a distribution, but specifically for
    evaluating a user-provided expression.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of "var". For example, "a + var * b".
        pattern_name (str): the name for this class of pattern (e.g. "temporal").
        name (str): the name for this particular pattern (e.g. "seasonal_exposure").
        sim (ss.Sim): usually determined on initialization; the sim to use if needed.
        module (ss.Module): the module to use if needed.
        debug (bool): whether to show debugging output.
        kwargs (dict): parameters of the pattern (e.g. a=2, b=0) stored in self.pars.

    Example:
        pattern = Pattern("a + var * b", a=2, b=0)
        y = pattern(var_array)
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
        self.pars = sc.objdict(kwargs)  # The user-defined keyword arguments
        self.module = module
        self.sim = sim
        self.debug = debug

        # Internal attributes
        self._pars = None
        self.trace = None  # path of this object within the parent
        self.ready = True
        self.initialized = False

        # Perform basic validation and initialize
        self.validate_equation()
        self.initialize()
        return

    def __repr__(self):
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eqstr = f"y={self.equation}, " if self.equation is not None else ""
        return f"{classname}({tracestr}, {eqstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """
        Alias to self.evaluate(var). If var is None, returns None.
        """
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a string with a full display of the object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Print or return details of the object's current state.
        """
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
        Optionally, perform checks that the equation is well-formed.
        Currently does not enforce strict checking beyond what's in numexpr.
        """
        # For example: parse with a simple parser or do a test evaluation
        # but here we just trust the user or rely on numexpr's error messages.
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        If passing positional arguments, they are assigned in order to
        existing parameter keys. If passing keywords, update by key name.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both (args={len(args)}, "
                    f"kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Basic initialization step. 
        Optionally override the stored sim or module if provided.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional."
            ss.warn(msg)

        # Link sim/module if provided
        self.link_sim(sim)
        self.link_module(module)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting an existing one if overwrite=True"""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Shortcut for linking the module"""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the stored equation for a given array (or scalar) 'var'.
        The parameter dictionary is updated so that 'var' is placed in local scope
        when numexpr evaluates the expression.

        Returns:
            A numpy array with the same shape as the input argument 'var'
            containing the pattern values.
        """
        # Copy all user parameters, plus the item 'var'
        # If the user stored them under 'pars', ensure we can retrieve them
        # Typically, you'd do something like self.pars.update(...)
        # but we assume the main numeric parameters are top-level in self.pars.
        local_scope = sc.dcp(self.pars)
        local_scope["var"] = var
        result = ne.evaluate(self.equation, local_dict=local_scope)
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate sample data (var, y) for plotting or other uses.
        'var' is assumed to be 1D. 
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var_2d = var[np.newaxis, :]  # shape (1, len(var)) for ease if needed
        y = self.evaluate(var_2d)
        return var, y.flatten()

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern over a convenient domain.

        data_kw (dict): pass custom 'vmin', 'vmax', 'step' to generate_data()
        fig_kw (dict): passed to matplotlib.figure() for controlling figure
        var_name (str): x-axis label for the independent variable
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, label=self.equation)
        plt.title(f"Pattern: {self.name}" if self.name else str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(self.equation)
        plt.legend()
        plt.show()
        return


class StateVariable(ss.BaseArr):
    """
    A simple array-like container for an internal state variable, analogous to
    starsim's Result class, but for internal states rather than final outputs.

    In this refactoring, we inherit from ss.BaseArr instead of np.ndarray,
    to align with the updated starsim library approach.
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=None):
        """
        Create a new state variable.

        Args:
            module (str): Parent module name (e.g. "disease", "demographics").
            name (str): Name of the variable (e.g. "exposure").
            shape (int or tuple): The shape of the underlying array.
            dtype (dtype): The dtype for the data (e.g. float).
            scale (bool): Whether or not the variable scales by population
                          size; not used internally, just stored.
        """
        super().__init__(values=None)
        self.module = module
        self.name = name
        self.scale = scale
        self.dtype = dtype
        if shape is not None:
            self.values = np.zeros(shape=shape, dtype=self.dtype)
        return

    def __repr__(self):
        # Emulate the style used by starsim's Result class
        cls_name = self.__class__.__name__
        modstr = f"{self.module}." if self.module else ""
        namestr = self.name if self.name else "<unnamed>"
        arrstr = super().__repr__()  # or self.values?
        return f"{cls_name}({modstr}{namestr}):\n{arrstr}"

    def to_df(self):
        """
        Convert the state variable to a Pandas DataFrame.
        """
        import pandas as pd

        # Just store each item in a single column with the variable's name
        # If needed, we could retrieve a time index from somewhere
        df = pd.DataFrame({self.name: self.values})
        return df


class StateVariables(ss.ndict):
    """
    A container (dictionary-like) for multiple StateVariable objects,
    using starsim's ndict to store them by name.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Append a new StateVariable, converting from common input formats
        like list, tuple, or dict if necessary.
        """
        if isinstance(arg, (list, tuple)):
            state_var = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_var = StateVariable(self._module, **arg)
        else:
            state_var = arg
        if state_var.module != self._module:
            state_var.module = self._module

        super().append(state_var, key=key)
        return

    def to_df(self):
        """
        Convert each StateVariable in this container to a Pandas DataFrame.
        This is just a placeholder; you could choose to combine them in a
        variety of ways, e.g. columns for each variable.
        """
        # As a minimal placeholder:
        import pandas as pd

        dfs = []
        for key, sval in self.items():
            df = sval.to_df()
            if df is not None:
                dfs.append(df)
        if len(dfs):
            # For example, join on index
            out = dfs[0]
            for df in dfs[1:]:
                out = out.join(df, how="outer")
        else:
            out = pd.DataFrame()
        return out

    def plot(self):
        """
        Minimal placeholder for plotting state variables.
        Typically, you'd loop over each StateVariable and call .values or .plot() 
        if it existed.
        """
        for key, sval in self.items():
            # No direct plotting method on StateVariable besides using its values
            plt.figure()
            plt.plot(sval.values, label=key)
            plt.title(f"StateVariable: {key}")
            plt.xlabel("Index")
            plt.ylabel("Value")
            plt.legend()
            plt.show()
        return
