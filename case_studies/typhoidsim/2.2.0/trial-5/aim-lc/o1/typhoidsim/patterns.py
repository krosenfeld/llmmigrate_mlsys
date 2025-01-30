"""
Classes that support introducing simple 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data. Compatible with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


# Provide a default granularity for plotting, if none is supplied.
# Previously: import typhoidsim.defaults as tyd
# We define our own constant here to maintain functionality.
DEFAULT_PLOT_GRANULARITY = 50


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Similar to starsim's
    Dist classes, can be expanded in functionality.

    Args:
        equation (str): required; a string that defines the pattern
            as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): the sim to use for context, if needed
        module (Module): the module to use for context, if needed
        debug (bool): whether to print debug messages
        kwargs (dict): parameters of the pattern

    Examples:
        pattern = Pattern("a + var * b", pars={'a':2, 'b':0})
        res = pattern(var_array)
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
        self.pars = sc.dictobj(kwargs)  # Extra user-defined kwargs
        self.sim = sim
        self.module = module
        self.debug = debug

        # Internals
        self._pars = None  # Validated/transformed parameters, if needed
        self.trace = None  # Path of this object within a parent
        self.ready = True
        self.initialized = False

        # Perform initial setup
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        if classname == "Pattern" and self.equation is not None:
            eqstr = f"y={self.equation}, "
        else:
            eqstr = ""
        return f"ss.{classname}({tracestr}, {eqstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object."""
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
        Perform any checks to ensure the equation is valid.
        This can include stricter checks if needed.
        Currently, no explicit checks are done.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern or update its parameters.

        Args:
            equation (str): new equation to set
            args (list): positional arguments to update parameters
            kwargs (dict): named parameters to update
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
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern object, linking to a module or sim if needed."""
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized. Use force=True if intentional."
            ss.warn(msg)

        # Link to module/sim prior to finalizing
        self.link_sim(sim)
        self.link_module(module)

        self.validate_equation()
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

        The argument ``var`` can represent time, age, or a spatial dimension.
        Could be a single value or an array.

        Important: your equation must use 'var' as the variable name.
        For example: equation="var * a + b"
        """
        # We'll copy 'pars' subdict named 'pars' if it exists, or else entire self.pars
        # to avoid confusion. If the user hasn't stored them in self.pars['pars'], fallback:
        local_pars = sc.cp(self.pars.get('pars', self.pars))
        local_pars['var'] = var
        return ne.evaluate(self.equation, local_dict=local_pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting or analyzing.

        NOTE: The variable in the equation expression is "var".

        Args:
            vmin (float): minimum value of the domain
            vmax (float): maximum value of the domain
            step (float): step size; if None, automatically chosen
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        # Make it 2D to demonstrate vectorized operation; not strictly needed
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern for demonstration or debugging.

        Args:
            data_kw (dict): extra kwargs for generate_data()
            fig_kw (dict): extra kwargs for plt.figure()
            var_name (str): label for the x-axis
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, label=self.equation)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(str(self.equation))
        plt.legend()
        plt.show()
        return


class StateVariable(np.ndarray):
    """
    A class for storing an internal state array, with optional scaling
    or references to a parent module. Functionally similar to starsim's
    Result object, but used for internal states.

    Args:
        module (str): the module or name of the module
        name (str): the name of this state variable
        shape (int or tuple): the shape of the array
        dtype (type): the dtype to use
        scale (bool): whether or not the result scales with population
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
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert to a pandas DataFrame.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A container for multiple StateVariable objects, analogous to how
    starsim Results works for storing multiple results.

    Args:
        module (str or Module): reference to a parent module
        strict (bool): if True, disallow adding new keys after creation
        *args, **kwargs: passed to ss.ndict initialization
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable to this container.

        Args:
            arg (StateVariable or dict): can be a StateVariable or
                dict with keys for StateVariable constructor
            key (str): optional key to store under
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
        Convert all stored StateVariables into a single pandas
        DataFrame, or an object storing multiple DataFrames.
        Not yet implemented.
        """
        # Placeholder
        pass

    def __repr__(self, *args, **kwargs):
        """
        Override default representation.
        """
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Optional method to plot all StateVariables.
        Not yet implemented.
        """
        pass
