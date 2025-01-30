"""
Classes that define "pre-defined" spatiotemporal profiles (patterns) and provide
a generic state variable class compatible with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


##############################################################################
# Constants and defaults
##############################################################################

# If you have a separate defaults file you may load it from there.
# For demonstration, define a local default for the resolution used in plotting.
DEFAULT_PLOT_GRANULARITY = 50


##############################################################################
# Pattern class
##############################################################################

class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable (like age, time, or other agent-space concept). Uses numexpr
    to evaluate a string-based expression. Similar in spirit to a
    distribution-like object from starsim, but specialized for user-defined
    functional forms.

    Args:
        equation (str): a required string defining the pattern as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this specific pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): optionally supply a Sim to link to
        module (ss.Module): optionally supply a Module to link to
        debug (bool): whether to print additional debug info
        kwargs (dict): user-defined key-value pairs for parameters of the pattern

    Examples:
        pattern = Pattern("a + var * b", pattern_name="temporal",
                          name="test_pattern", a=2, b=0)
        # Evaluate pattern at var=3
        result = pattern(3)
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
        self.pars = sc.dictobj(kwargs)  # Store any pattern-specific parameters
        self.module = module
        self.sim = sim
        self.debug = debug

        self._pars = None  # Internal copy of parameters for evaluation
        self.trace = None  # For storing reference path, if desired
        self.ready = True
        self.initialized = False

        # Run initial checks and marking as initialized
        self.validate_equation()
        self.initialize()

    def __repr__(self):
        """String display for quick debugging."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        if self.equation is not None:
            eqstr = f"y={self.equation}"
        else:
            eqstr = "<no equation>"
        return f"{classname}({tracestr}, {eqstr}, pars={dict(self.pars)})"

    def disp(self):
        """Return full display of the object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the state of the pattern, including its parameters and equation.
        If output=True, return a dictionary rather than printing.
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

    def __call__(self, var=None):
        """Alias to self.evaluate()."""
        if var is None:
            return None
        return self.evaluate(var)

    def validate_equation(self):
        """
        Optionally validate that the equation is well-formed. Currently a placeholder.
        For stricter validation, consider adding checks or using a parser.
        """
        # Example:
        # pass
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Mark as initialized, optionally re-link to sim or module if provided.

        Args:
            trace (str): A path or trace name for this pattern within a larger context
            module (ss.Module): A module to link to
            sim (ss.Sim): A sim to link to
            force (bool): If True, re-initialize even if already done
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True to re-initialize."
            ss.warn(msg)
            return self

        # Link objects if provided
        self.trace = trace or self.trace
        self.link_module(module, overwrite=bool(module))
        self.link_sim(sim, overwrite=bool(sim))

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link to a sim if not already linked, or if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link to a module if not already linked, or if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Modify the equation or one of more parameters.

        Args:
            args (list): can be used to update parameter values in order
            equation (str): if provided, override the equation
            kwargs (dict): key-value pairs to update parameters
        """
        # Update equation
        if equation:
            self.equation = equation
            self.validate_equation()

        # If args are used, map them to existing keys in self.pars
        if args:
            if kwargs:
                msg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(msg)
            else:
                param_keys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[param_keys[i]] = arg

        # If kwargs are used, just update directly
        if kwargs:
            self.pars.update(kwargs)
        return

    def evaluate(self, var):
        """
        Evaluate the pattern's equation at the supplied values of var.

        Args:
            var (array-like): input domain, e.g. time or age

        Returns:
            out (array-like): evaluated pattern
        """
        # Make a local copy of parameters so we can add "var" without overwriting
        self._pars = sc.dcp(self.pars)
        self._pars["var"] = var
        out = ne.evaluate(self.equation, local_dict=self._pars)
        return out

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate sample data of the pattern over [vmin, vmax].

        Args:
            vmin (float): start of the range
            vmax (float): end of the range
            step (float): increment step

        Returns:
            var (array): domain values
            y (array): pattern values
        """
        if step is None:
            # Use a default step, e.g.:
            step = float(vmax - vmin) / float(DEFAULT_PLOT_GRANULARITY)

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # shape = (1, n)
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Quick plotting for the pattern. By default, plot from 0 to 128.

        Args:
            data_kw (dict): passed to generate_data()
            fig_kw (dict): passed to plt.figure()
            var_name (str): what to label the x-axis with
        """
        data_kw = data_kw or {}
        fig_kw = fig_kw or {}

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, label=self.equation)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"Pattern: {self.equation}")
        plt.legend()
        return plt.gca()


##############################################################################
# StateVariable and StateVariables classes
##############################################################################

class StateVariable(ss.BaseArr):
    """
    A basic array-like container for storing and labeling internal state
    (analogous to a "Result" in starsim, but used for internal states).

    Args:
        name (str): name of the state variable
        module (str): name of the parent module (optional)
        shape (int or tuple): shape of the array, e.g. npts or (npts, 2)
        dtype (type): array dtype (e.g. float)
        scale (bool): whether this quantity scales with population size
    """

    def __init__(self, name=None, module=None, shape=None, dtype=None, scale=None):
        # Set attributes
        self.name = name
        self.module = module
        self.scale = scale

        # Prepare underlying array data
        self.shape = shape
        self.dtype = dtype
        super().__init__(values=None)  # Let init_values handle creation

        # Now initialize
        self.init_values()

    def init_values(self, values=None, force=False):
        """
        Initialize or re-initialize the array data.

        Args:
            values (array): if provided, override shape/dtype
            force (bool): if True, re-initialize even if already done
        """
        reinit = (self.values is None) or force
        if reinit:
            if values is not None:
                arr = np.array(values, dtype=self.dtype)
                self.shape = arr.shape
                self.dtype = arr.dtype
                self.values = arr
            else:
                # If shape is not set, default to length=1
                shp = (1,) if not self.shape else self.shape
                dtp = self.dtype or float
                self.values = np.zeros(shape=shp, dtype=dtp)
        return self.values

    def __repr__(self):
        # For display, replicate the style used by starsim's new Result objects
        modstr = f"{self.module}." if self.module else ""
        key = f"{modstr}{self.name}" if self.name else "<unnamed>"
        cls = self.__class__.__name__
        arr = super().__repr__()
        return f"{cls}({key}):\n{arr}"

    def to_df(self):
        """
        Convert this state variable to a Pandas DataFrame.
        """
        return sc.dataframe({self.name: self.values})


class StateVariables(ss.ndict):
    """
    An ndict container to hold multiple StateVariable objects.

    Args:
        module (ss.Module or str): the parent module or module name
        strict (bool): if True, raises errors on unknown keys
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)

    def append(self, arg, key=None):
        """
        Add a new StateVariable (or dict describing it) to this container.
        """
        if isinstance(arg, dict):
            # Construct a new StateVariable using the parent's module
            # unless the user explicitly sets "module" in the dict
            if "module" not in arg:
                arg["module"] = self._module
            sv = StateVariable(**arg)
        elif isinstance(arg, (list, tuple)):
            # E.g. (name, shape, dtype, scale)
            # Convert to a dictionary
            # e.g. append(('myvar', (10,), float, True))
            argdict = dict(name=arg[0], shape=arg[1], dtype=arg[2] if len(arg) > 2 else None,
                           scale=arg[3] if len(arg) > 3 else None, module=self._module)
            sv = StateVariable(**argdict)
        else:
            # Already a StateVariable?
            sv = arg
            if sv.module is None:
                sv.module = self._module

        super().append(sv, key=key)

    def to_df(self):
        """
        Merge all state variables into one dataframe (column per variable).
        """
        dfs = []
        for k, sv in self.items():
            if hasattr(sv, "to_df"):
                df = sv.to_df()
                dfs.append(df)
        if len(dfs):
            out = dfs[0]
            for df2 in dfs[1:]:
                out = out.merge(df2, how="outer", left_index=True, right_index=True)
            return out
        else:
            return None

    def plot(self, style="fancy", fig=None, fig_kw=None, plot_kw=None):
        """
        Simple faceted plotting for all state variables in one figure.
        """
        fig_kw = sc.mergedicts(fig_kw)
        plot_kw = sc.mergedicts(dict(lw=2), plot_kw)
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(self), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            for ax, (k, sv) in zip(axs, self.items()):
                # If 1D, just plot
                ax.plot(sv.values, **plot_kw)
                ax.set_title(f"{sv.module}.{sv.name}" if sv.module else sv.name)
                ax.set_xlabel("Index")
                ax.set_ylabel(sv.name)
            sc.figlayout(fig)
        return ss.return_fig(fig)
