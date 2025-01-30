# patterns.py (example filename)

"""
Classes that support introducing “pre-defined” spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data, and are loosely inspired
by the distribution-based approach used in starsim.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]

# A local default for how "fine" to sample the domain when generating data for plotting.
DEFAULT_PLOT_GRANULARITY = 128


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. It uses numexpr to evaluate
    the expression. Loosely mimics the style of starsim's Dist class.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): usually determined on initialization; the sim to use as input
        module (ss.Module): likewise, the module to use as input
        debug (bool): print debugging information
        kwargs (dict): parameters of the pattern (passed in as .pars)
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

        # Tracking
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()

        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        patstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                patstr = f"y={self.equation}, "
        string = f"{classname}({tracestr}, {patstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

    def disp(self):
        """Return full display of the Pattern object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the current state of the Pattern object, including parameters and equation.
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
        (Optional) Validate that the equation is well-formed or uses
        only supported operators. Not currently implemented.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Update (change) the equation of this pattern, or one or more of its parameters.

        Args:
            equation (str): a new equation string, if desired
            *args, **kwargs: can be used to update self.pars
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
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Initialize the pattern. Usually automatically called upon creation.

        Args:
            trace (str): path or identifier for debugging
            module (ss.Module): if provided, link to it
            sim (ss.Sim): if provided, link to it
            force (bool): re-initialize if already initialized
        """
        if self.initialized is True and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional."
            ss.warn(msg)

        # Handle the sim, module
        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Shortcut for linking the module, only overwriting if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, or age, or any other dimension.
        """
        # We store the parameters in a local dict, then rename "var" accordingly
        self._pars = sc.cp(self.pars.get("pars", {}))
        self._pars["var"] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0.0, vmax=128.0, step=None):
        """
        Generate (x, y) data based on the equation from vmin to vmax, in steps of 'step'.

        The variable name in the equation must be "var".
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot a discretized version of this pattern from vmin to vmax.

        Args:
            data_kw (dict): optional keyword arguments for generate_data()
            fig_kw (dict): optional dict for plt.figure() calls
            var_name (str): label for the x-axis
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return


class StateVariable(np.ndarray):
    """
    A class for storing an internal model "state variable" in array form.

    While starsim has 'Result' arrays that capture final or
    processed outputs, a 'StateVariable' can be used within a module where
    the data might not map one-to-one to a final reported "Result."

    This class is basically a NumPy array with a few extra attributes
    (module, name, scale).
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
        """Ensure e.g. scalar operations return a scalar, not a StateVariable."""
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert this StateVariable to a (very simple) dataframe with one column.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    Container for storing multiple StateVariable objects within a module.

    Mostly identical in design to how Starsim handles results with a specialized
    dictionary class, but adapted for internal state variables.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Append one or more new StateVariable objects to this container.
        """
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        else:
            state_variable = arg

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert all state variables in this container to a single dataframe.
        """
        dfs = []
        for name, sv in self.items():
            if isinstance(sv, StateVariable):
                df = sv.to_df()
                dfs.append(df)
        if len(dfs):
            outdf = dfs[0]
            for d in dfs[1:]:
                outdf = outdf.join(d, how="outer")
            return outdf
        else:
            return None

    def plot(self):
        """
        (Optional) method to plot state variables from this container collectively.
        """
        df = self.to_df()
        if df is None or not len(df):
            print("No state variables to plot.")
            return
        df.plot(title=f"StateVariables: {self._module}")
        plt.xlabel("Index")
        plt.show()