"""
Classes that support introducing "pre-defined" spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data, analogous to how starsim handles
distributions but for deterministic expressions rather than random variates.
"""

import numpy as np
import numexpr as ne
import sciris as sc
import matplotlib.pyplot as plt

import starsim as ss

# If you have typhoidsim or other external defaults, retain them here; otherwise comment them out or replace as needed
import typhoidsim.defaults as tyd  # For default_plot_granularity if still relevant


__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern(ss.Base):
    """
    Base class for evaluating a function of an independent variable like age, time,
    or other "agent-space." Conceptually similar to a "Dist," but instead of
    generating random numbers, it computes a deterministic expression via numexpr.

    Args:
        equation (str): required; a string that defines the pattern
            as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): usually determined at initialization; the sim to use
        module (ss.Module): likewise, the module to use
        debug (bool): whether to enable debugging output
        kwargs (dict): additional parameters for the pattern

    Example:
        pattern = Pattern("a + var * b", pars={'a': 2, 'b': 0})
        # Evaluate the pattern at some independent variable "v"
        yvals = pattern(var=v)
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
        super().__init__()
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.sim = sim
        self.module = module
        self.debug = debug

        # Parameters for the pattern; e.g. {"pars": {"a":2, "b":0}}
        # or just a={"a":2,"b":3} etc. If "pars" is used, see evaluate() below
        self.pars = sc.dictobj(kwargs)

        self.trace = None
        self.ready = False
        self.initialized = False

        self.init()

    def __repr__(self):
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        patstr = f"y={self.equation}" if self.equation else "<empty equation>"
        return f"{classname}({tracestr}, {patstr}, pars={dict(self.pars)})"

    def init(self, trace=None, module=None, sim=None, force=False):
        """
        Final initialization step, analogous to starsim's "init()" methods.
        """
        if self.initialized and not force:  # Already initialized
            ss.warn(f"{self} is already initialized; use force=True to reinitialize.")
            return

        # Link up with sim/module if specified
        if sim is not None:
            self.sim = sim
        if module is not None:
            self.module = module
        self.trace = trace or self.trace

        # (Optional) Validate the equation here, or process parameters if needed
        self.validate_equation()

        # Mark as ready
        self.ready = True
        self.initialized = True

    def validate_equation(self):
        """
        Basic placeholder for validating equation syntax.
        Expand as required if you want more robust validation.
        """
        # e.g., parse with numexpr, check allowed operators, etc.
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Update the pattern equation or one or more parameters.
        If no equation is provided, just update parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()

        # Convert from positional args if used
        if args:
            if kwargs:  # Not allowed to mix
                errormsg = (
                    f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg

        if kwargs:
            self.pars.update(kwargs)

    def evaluate(self, var):
        """
        Evaluate the pattern at the provided independent variable "var," e.g. time or age.

        If you have stored your main parameters under "pars={'a':2,'b':3}", note that
        they should be in self.pars["pars"]. Otherwise, if your parameters are directly
        in self.pars, just adjust the code to match your usage.
        """
        # By default, assume self.pars contains a subdict "pars" that holds the actual parameters,
        # plus "var" placed into that dict for evaluating the expression. Adjust as needed.
        local_dict = {}
        # If you are storing parameters in self.pars["pars"], uncomment this:
        # local_dict = sc.dcp(self.pars.get('pars', {}))

        # If storing them directly in self.pars, do this:
        local_dict = sc.dcp(self.pars)

        # Insert the variable
        local_dict["var"] = var

        # Evaluate using numexpr
        out = ne.evaluate(self.equation, local_dict=local_dict)
        return out

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting, or other uses, by sampling evenly from
        vmin to vmax. By default, uses 'typhoidsim.defaults' for step size.
        Adjust as needed if you remove or rename that reference.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        # Evaluate
        y = self.evaluate(var)
        return var, y

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Quick plot of this pattern over some domain, e.g. for debugging.
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        fig = plt.figure(**fig_kw)
        ax = fig.add_subplot(111)

        x, y = self.generate_data(**data_kw)
        ax.plot(x, y)

        ax.set_title(str(self))
        ax.set_xlabel(var_name or "var")
        ax.set_ylabel(f"{self.equation}")

        plt.tight_layout()
        return fig


class StateVariable(ss.BaseArr):
    """
    A simple BaseArr-like container for internal states (e.g., "Exposed," "Latent," etc.).
    Distinguishes from a "Result" if the latter is used for final simulation outputs.

    Args:
        module (str): the name of the parent module
        name (str): the name for this state (e.g. "exposed_pop")
        shape (int/tuple): shape of the array
        dtype (type): data type of the array
        scale (bool): whether or not this state scales by population size
        values (array): optional, prepopulation with these values
    """

    def __init__(self, module=None, name=None, shape=None, dtype=float, scale=None, values=None):
        super().__init__(values=values, dtype=dtype)
        self.module = module
        self.name = name
        self.scale = scale
        self.shape = shape if shape is not None else (len(self.values),) if self.values is not None else None
        self.init_values()

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__()  # BaseArr's __repr__()
        out = f"{cls_name}({modulestr}{self.name}): {arrstr}"
        return out

    def init_values(self, values=None, force=False):
        """
        Complete array initialization. Similar to how "Result" is done in starsim.
        """
        if (self.values is None or force) and (self.shape is not None):
            self.values = np.zeros(shape=self.shape, dtype=self.dtype)
        elif values is not None:
            self.values = np.array(values, dtype=self.dtype)

    def to_df(self):
        """
        Convert this state variable to a dataframe with one column, named self.name.
        """
        if self.values is None:
            return sc.dataframe()
        df = sc.dataframe({self.name: self.values})
        return df


class StateVariables(ss.ndict):
    """
    Similar to starsim's Results container, but for internal state variables.
    Holds multiple `StateVariable` objects, each of which internally is a BaseArr
    with name, module, etc.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)

    def append(self, arg, key=None):
        """
        Add a new StateVariable into this container. Accepts either an existing
        StateVariable or arguments to build one.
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
        Optionally convert all the state variables into a combined dataframe.
        Each column is the name of a StateVariable.
        """
        if not len(self):
            return sc.dataframe()
        dfs = []
        for k, v in self.items():
            if isinstance(v, StateVariable):
                df = v.to_df()
                dfs.append(df)
        out = sc.merge(*dfs) if len(dfs) else sc.dataframe()
        return out

    def __repr__(self, *args, **kwargs):
        """
        Basic display, following the style of starsim's Results or ndict.
        """
        return super().__repr__(*args, **kwargs)

    def plot(self, style="fancy", fig_kw=None, plot_kw=None):
        """
        Quick utility to plot each StateVariable in this container.
        This is intentionally simple; customize as needed.
        """
        import math
        import matplotlib.pyplot as plt

        fig_kw = sc.mergedicts(dict(figsize=(10, 6)), fig_kw)
        plot_kw = sc.mergedicts(dict(lw=2), plot_kw)

        n_vars = len(self)
        nrows = int(math.ceil(np.sqrt(n_vars)))
        ncols = int(math.ceil(n_vars / nrows))

        with sc.options.with_style(style):
            fig, axs = plt.subplots(nrows=nrows, ncols=ncols, **fig_kw)
            axs = np.array(axs).reshape(-1)  # Flatten in case it's ragged

            for ax, (key, var) in zip(axs, self.items()):
                if var.values is not None and len(var.values):
                    ax.plot(var.values, **plot_kw)
                    title = f"{var.module}.{var.name}" if var.module else var.name
                    ax.set_title(title)
                else:
                    ax.text(0.5, 0.5, f"No data in {key}", transform=ax.transAxes,
                            ha="center", va="center", color="red")
            sc.figlayout(fig=fig)

        return fig


# If you have additional classes or expansions, add them here.
# The main refactor changes:
# - "StateVariable" now inherits from starsim's "BaseArr" rather than numpy.ndarray directly
# - "StateVariables" manages a container of them, akin to "Results"
# - "Pattern" can inherit from "ss.Base" for consistent usage
# - The code style is updated to match starsim's patterns for initialization and usage,
#   preserving the original docstrings and functionality.
