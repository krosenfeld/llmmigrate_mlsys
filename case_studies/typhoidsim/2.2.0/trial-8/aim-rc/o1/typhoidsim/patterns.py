"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data, and are designed
to be compatible with starsim.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


# A local default plot granularity (replaces references to other defaults)
DEFAULT_PLOT_GRANULARITY = 128


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Loosely analogous to a
    starsim distribution but focusing on deterministic, expression-driven patterns.

    Args:
        equation (str): Required; a simple string defining the pattern
            as a function of var, e.g. 'a + var*b'.
        pattern_name (str): The name for this class of pattern (e.g. "temporal").
        name (str): The name for this particular pattern instance
            (e.g. "seasonal_modulation_exposure").
        sim (Sim): The starsim Sim object to link (if relevant).
        module (Module): The starsim Module to link (if relevant).
        debug (bool): Whether to display debugging messages.
        kwargs (dict): Dictionary of parameters. The special key "pars" is
            used to store parameters to fill into the equation when evaluating.

    **Example**::

        pattern = Pattern("a + var * b",
                          pattern_name="line",
                          pars={'a': 2, 'b': 0.5})
        y = pattern.evaluate(np.linspace(0,10,50))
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
        self.module = module
        self.sim = sim
        self.debug = debug

        # Use "pars" key if provided, otherwise store everything directly in self.pars.
        # Typically, the user might provide 'pars={"a":2,"b":3}', but if not, handle gracefully.
        self.pars = sc.dictobj(kwargs)
        if "pars" not in self.pars:
            self.pars["pars"] = dict()

        self._pars = None
        self.trace = None  # The path of this object within a parent, optional
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show basic state of the object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eqnstr = f"y={self.equation}, "
        parsdict = dict(self.pars) if hasattr(self, 'pars') else {}
        string = f"{classname}({tracestr}, {eqnstr}pars={parsdict})"
        return string

    def __call__(self, var=None):
        """
        Alias to self.evaluate(var). If var is None, returns None.
        """
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a full display of object content."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the state of the object, including equation and parameters.

        Args:
            output (bool): whether to return instead of printing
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
        Optional method to perform checks that the equation is well-formed.
        Not implemented by default.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            equation (str): If provided, update the equation
            args (tuple): If provided, used to update the existing parameters in order
            kwargs (dict): Key-value pairs to update parameters
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars["pars"].keys())
                for i, arg in enumerate(args):
                    self.pars["pars"][parkeys[i]] = arg
        if kwargs:
            self.pars["pars"].update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Initialize the pattern, e.g. link to a sim or module.

        Args:
            trace (str): A path, if relevant.
            module (Module): If provided, link.
            sim (Sim): If provided, link.
            force (bool): re-initialize even if it is already done.
        """
        if self.initialized is True and not force:
            msg = (
                f"Pattern {self} is already initialized; use force=True to re-initialize"
            )
            ss.warn(msg)

        # Optionally link sim and module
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
        Evaluate the equation for the domain represented by `var`.
        Typically `var` is an array, which might represent time or age, etc.

        The stored dictionary self.pars["pars"] is used to supply parameters
        for the equation.

        Args:
            var (float/array): The independent variable over which to evaluate.

        Returns:
            Array of shape matching var with the expression evaluated.
        """
        # Make a local copy
        self._pars = sc.dcp(self.pars["pars"])
        self._pars["var"] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate pre-computed data for plotting or other analysis.

        Args:
            vmin (float): Minimum value for var
            vmax (float): Maximum value for var
            step (float): Step size between vmin and vmax

        Returns:
            (x, y) arrays suitable for plotting
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern as a function of var.

        Args:
            data_kw (dict): Passed to generate_data()
            fig_kw (dict): Passed to plt.figure()
            var_name (str): Label for the x-axis (e.g., "time", "age", etc.)
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, lw=2, alpha=0.8)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.grid(True)
        return


class StateVariable(np.ndarray):
    """
    A structure to hold an internal 'state variable' of a system or module.

    It acts similarly to a starsim Result but is meant for capturing
    intermediate or internal states that may, or may not, directly map to
    final outputs or results.

    Attributes:
        module (str): The name of a parent module, if relevant
        name (str): The name of the state variable
        scale (bool): If True, the values can be scaled by population size

    **Example**::

        sv = StateVariable(name='exposure', shape=(50,), dtype=float)
        sv[:] = np.linspace(0,10,50)

        print(sv)
        # StateVariable(exposure):
        # array([...])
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
        # Remove the leading class name from the array's repr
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
        NumPy override to return a scalar when shape=().
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Convert to a dataframe (e.g. for exporting)."""
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A container for storing multiple `StateVariable` objects in a dictionary-like
    structure, keyed by name, belonging to a specified module.

    Example usage::

        svs = StateVariables(module='my_disease')
        svs['exposure'] = StateVariable(name='exposure', shape=(100,))
        svs['susceptibility'] = StateVariable(name='susceptibility', shape=(100,))

        # Access by name
        sus = svs['susceptibility']
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Override append to ensure any appended object is a StateVariable,
        or is used to create one.
        """
        if isinstance(arg, (list, tuple)):
            # e.g. passing (name, shape, dtype) or a dict with keywords
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        else:
            # Suppose the user is directly passing a StateVariable
            state_variable = arg

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        For demonstration, we simply combine each array into a single df.
        For more advanced usage, each StateVariable might have different lengths, etc.
        """
        dfdict = {}
        for k, sv in self.items():
            dfdict[k] = np.asarray(sv)
        return sc.dataframe(dfdict)

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Example plotting method, to illustrate how one might quickly look at each.
        """
        if not len(self):
            print("No state variables to plot.")
            return

        n_vars = len(self)
        nrows, ncols = sc.getrowscols(n_vars)
        fig = plt.figure()
        for i, (key, sv) in enumerate(self.items()):
            ax = fig.add_subplot(nrows, ncols, i + 1)
            ax.plot(sv, lw=2)
            ax.set_title(key)
            ax.grid(True)
        fig.suptitle(f"State variables for module={self._module}")
        plt.tight_layout()
        return fig

