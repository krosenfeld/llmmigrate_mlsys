"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data, and used within
the starsim library.
"""

import numpy as np
import numexpr as ne
import sciris as sc
import matplotlib.pyplot as plt
import starsim as ss


__all__ = ["Pattern", "StateVariable", "StateVariables"]

# A fallback for how finely the pattern is plotted by generate_data()
default_plot_granularity = 128


class Pattern:
    """
    Base class for evaluating a function of an independent variable (e.g., age or time).
    Similar to starsim's Distribution class, but here used for expressions.

    Args:
        equation (str)    : required; a string defining the pattern as a function of "var".
        pattern_name (str): optional, a short descriptor for this pattern, e.g. "temporal".
        name (str)        : the name for this particular pattern (e.g. "seasonal_modulation").
        sim (ss.Sim)      : automatically linked to a sim if provided.
        module (ss.Module): automatically linked to a module if provided.
        kwargs (dict)     : parameters used inside the equation (i.e., local_dict for numexpr).

    Example:
        pattern = Pattern("a + var * b", pattern_name="temporal", a=2, b=0)
        result  = pattern(var=10) # Evaluate at var=10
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
        self.sim = sim
        self.module = module
        self.debug = debug

        # User-defined parameters for the equation, e.g. a=2, b=0, etc.
        # We'll store them in self.pars. For convenience, you can do pattern.set(a=1,b=2).
        self.pars = sc.objdict(kwargs)

        self.trace = None
        self.ready = False
        self.initialized = False

        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else str(self.trace)
        cls_name = self.__class__.__name__
        eqstr = f"y={self.equation}" if self.equation else "<no eq>"
        return f"{cls_name}({tracestr}, {eqstr}, pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a printed (full) display of this object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the internal state of this Pattern object.
        If output=True, return a dict instead of printing.
        """
        keys = ["equation", "pattern_name", "name", "ready", "initialized", "pars"]
        data = {key: getattr(self, key, None) for key in keys}
        if output:
            return data
        else:
            print(f"{self}")
            for k, v in data.items():
                print(f"  {k}: {v}")
            return

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation, or one or more parameters in self.pars.

        Example:
            pattern.set(equation="var**2 + offset", offset=10)
        """
        # If changing the equation
        if equation is not None:
            self.equation = equation

        # If positional args were supplied, treat them as new parameter values
        # in the order of the current keys
        if args:
            if kwargs:
                err = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(err)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[parkeys[i]] = arg

        # If named kwargs were supplied, add/update
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Initialize this Pattern. By default, does minimal checks.
        Called automatically upon creation.
        """
        if self.initialized and not force:
            ss.warn(f"Pattern {self} is already initialized. Use force=True to re-initialize.")

        # Link to a sim or module if provided
        self.link_sim(sim)
        self.link_module(module)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Attach a Sim object if not already present, or if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Attach a Module object if not already present, or if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation at the given var. This is the core usage method.

        var can be a scalar or an array. The parameters stored in self.pars
        are sent to numexpr, with 'var' appended to them.

        Returns:
            A np.ndarray (or scalar) with the evaluated results.
        """
        local_dict = {k: v for k, v in self.pars.items()}
        local_dict["var"] = var
        # Evaluate the expression
        return ne.evaluate(self.equation, local_dict=local_dict)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting or debugging.

        Example:
            x, y = pattern.generate_data(vmin=0, vmax=100, step=1)
            plt.plot(x,y)

        Args:
            vmin (float): the start of the domain
            vmax (float): the end of the domain
            step (float): step size
        """
        if step is None:
            step = float(vmax - vmin) / default_plot_granularity

        varx = np.arange(vmin, vmax + step, step)
        varx_2D = varx[np.newaxis, :]  # shape(1, N)
        yvals = self.evaluate(varx_2D)  # shape(1, N)
        return varx, yvals.ravel()

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Simple helper to plot this pattern. The numeric domain is built
        by generate_data().

        data_kw can be passed to generate_data, e.g. dict(vmin=0, vmax=50, step=0.25).
        fig_kw can be passed to plt.figure, e.g. dict(figsize=(6,4)).
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, lw=2, label=f"{self.equation}")
        plt.title(f"{self.name or ''} pattern: {self.equation}")
        plt.xlabel(var_name or "var")
        plt.ylabel("Expression value")
        plt.legend()
        plt.tight_layout()
        return plt.gcf()


class StateVariable(ss.BaseArr):
    """
    Similar to starsim.Result, but used for internal states in modules.
    By default, it stores array values in self.values.

    Args:
        name   (str) : The name of this state (e.g. "susceptible_count")
        module (str) : The module name or ID
        shape  (int or tuple): shape of the underlying array; optional if values is passed
        dtype  (type): dtype for the array (default float)
        scale  (bool): if True, indicates this variable is scaled by pop_scale
        values (array): optional direct array of data
    """

    def __init__(self, name=None, module=None, shape=None, dtype=float, scale=False, values=None):
        super().__init__(values=values)
        self.name = name
        self.module = module
        self.scale = scale
        self.dtype = dtype
        self.shape = shape
        self.init_values()

    def __repr__(self):
        mod_str = f"{self.module}." if self.module else ""
        cls_name = self.__class__.__name__
        # e.g. "StateVariable(epi.susceptible_count):"
        key = f"{mod_str}{self.name}" if self.name else "<unnamed>"
        arr_str = super().__repr__()  # from BaseArr
        return f"{cls_name}({key}): {arr_str}"

    def init_values(self, values=None, force=False):
        """
        Initialize or re-initialize the .values array if needed.
        Similar to how starsim.Result does it.
        """
        if not self.initialized or force:
            values = sc.ifelse(values, self.values)
            if values is not None:
                # Convert to array
                self.values = np.array(values, dtype=self.dtype)
                self.shape = self.values.shape
            elif self.shape is not None:
                self.values = np.zeros(shape=self.shape, dtype=self.dtype)
            self.initialized = True
        return self.values

    @property
    def key(self):
        """Unique key, e.g. hiv.susceptible_count."""
        mod_str = f"{self.module}." if (self.module is not None) else ""
        nm_str = self.name if (self.name is not None) else "unnamed"
        return f"{mod_str}{nm_str}"

    def to_df(self, rename=False, **kwargs):
        """
        Convert to a Pandas DataFrame. If rename=True, use self.name
        as the column name; otherwise, use e.g. "value".
        """
        import pandas as pd

        colname = self.name if rename else "value"
        df = pd.DataFrame({colname: self.values}, **kwargs)
        return df


class StateVariables(ss.ndict):
    """
    Container to hold multiple StateVariable objects.
    Each key in this dict must map to a StateVariable,
    similarly to how starsim.Results or ndict are used.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Similar to how starsim.ndict handles appending:
        - If arg is a tuple/list, interpret them as arguments to StateVariable.
        - If arg is a dict, interpret them as a dict of kwargs to StateVariable.
        - Else, assume it is already a StateVariable. If module doesn't match, override it.
        """
        if isinstance(arg, (list, tuple)):
            # Patterns: (name, shape, dtype, scale, values?)
            sv = StateVariable(module=self._module, *arg)
        elif isinstance(arg, dict):
            sv = StateVariable(module=self._module, **arg)
        else:
            sv = arg
            if sv.module != self._module:
                sv.module = self._module

        super().append(sv, key=key)
        return

    def to_df(self):
        """
        Convert each StateVariable in this dict to a DataFrame and attempt to merge.
        If the shapes differ, store them separately in an sc.objdict or list.
        """
        import pandas as pd

        dfs = []
        for key, val in self.items():
            if isinstance(val, StateVariable):
                # possible same shape => attempt merges
                df = val.to_df(rename=True)
                df.rename(columns={val.name: key}, inplace=True)
                dfs.append(df)
        if not dfs:
            return None
        # Try merging
        out = dfs[0]
        for df in dfs[1:]:
            if len(df) == len(out):
                out = out.join(df, how="outer")
            else:
                # fallback: store separate
                if "misc" not in out.columns:
                    out["misc"] = sc.objdict()
                out["misc"][df.columns[0]] = df[df.columns[0]].values
        return out

    def __repr__(self, *args, **kwargs):
        text = super().__repr__(*args, **kwargs)
        return f"StateVariables({self._module}):\n{text}"

    def plot(self):
        """
        Simple multi-plot for each StateVariable. Could be improved
        (similar to starsim.Results.plot).
        """
        import math
        import matplotlib.pyplot as plt

        n = len(self)
        if not n:
            print("No state variables to plot.")
            return None

        nrows = math.ceil(math.sqrt(n))
        ncols = math.ceil(n / nrows)
        fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
        axs = np.ravel([axs])  # ensure array

        for i, (k, sv) in enumerate(self.items()):
            ax = axs[i]
            ax.plot(sv.values, lw=2)
            ax.set_title(f"{sv.key}")
        for j in range(i + 1, len(axs)):
            axs[j].set_visible(False)
        plt.tight_layout()
        return fig