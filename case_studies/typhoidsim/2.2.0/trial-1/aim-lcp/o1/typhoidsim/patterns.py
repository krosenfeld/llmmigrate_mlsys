"""
Classes that support introducing 'pre-defined' spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data, and are broadly inspired by
starsim's distribution framework, but specialized for numexpr-based equations.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern(ss.Base):
    """
    Base class for evaluating a function as a function of an independent variable
    (like age or time), or an "agent-space". It supports a numexpr-based equation
    string that references parameters and the variable "var".

    Args:
        equation (str): The equation as a string, e.g. "a + var*b"
        pattern_name (str): Optional name for this class of pattern (e.g. "temporal")
        name (str): Name for this particular pattern instance (e.g. "seasonal_modulation")
        sim (ss.Sim): The sim this pattern may be linked to
        module (ss.Module): A module this pattern may be linked to
        debug (bool): Whether to enable debug-mode output
        kwargs (dict): Additional parameters (stored in self.pars)

    Examples:
        pattern = Pattern("a + var*b", pars={'a':2,'b':0})
        res = pattern(var=10.0)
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
        super().__init__(name=name, label=pattern_name)
        self.equation = equation
        self.pars = sc.objdict(kwargs)  # store user-defined kwargs
        self.sim = sim
        self.module = module
        self.debug = debug

        # Internal
        self.trace = None
        self.ready = False
        self.initialized = False

        # Basic validation
        self.validate_equation()

        # Automatically initialize
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else self.trace
        classname = self.__class__.__name__
        eqstr = f"y={self.equation}"
        labelstr = f", label={self.label}" if self.label else ""
        return f"{classname}({tracestr}{labelstr}, {eqstr}, pars={dict(self.pars)})"

    def __call__(self, var=None):
        """
        Alias to self.evaluate(var). If var is None, returns None.
        """
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a printed display of the object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object."""
        keys = ["pars", "equation", "ready"]
        data = {key: getattr(self, key, None) for key in keys}
        s = f"{self}\n"
        for key, val in data.items():
            s += f"{key:>12s} = {val}\n"
        if output:
            return data
        else:
            print(s)
            return

    def validate_equation(self):
        """
        Perform any checks on the equation string as needed.

        Note: Numexpr 2.8.5+ prohibits certain operators by default. This method
        can be extended to handle advanced checking or sanitization for security.
        """
        # Minimal check for now
        if not isinstance(self.equation, str):
            errormsg = f'Equation must be a string, not {type(self.equation)}'
            raise TypeError(errormsg)
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.
        If positional arguments are provided, they will be mapped onto existing parameter keys in order.
        """
        if equation is not None:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    key = parkeys[i]
                    self.pars[key] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Perform initialization of the pattern object, linking or overwriting the
        sim and module if necessary.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional"
            ss.warn(msg)
            return self

        # Link the sim and module if provided
        self.link_sim(sim=sim, overwrite=force)
        self.link_module(module=module, overwrite=force)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting if overwrite=True."""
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
        Calculate the pattern values for the given variable(s).

        Args:
            var (scalar/array): variable to use in the equation
        Returns:
            array or scalar with the pattern evaluated
        """
        # Make a copy of the parameters so we can insert "var" without permanently modifying them
        local_dict = dict(self.pars)  # shallow copy
        local_dict["var"] = var
        out = ne.evaluate(self.equation, local_dict=local_dict)
        return out

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate a 1D array of (var, y) pairs for plotting or debugging.

        Args:
            vmin (float): minimum value of var
            vmax (float): maximum value of var
            step (float): increment between var values
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Simple plot of the generated data. Uses generate_data() internally.

        Args:
            data_kw (dict): passed to generate_data()
            fig_kw (dict): passed to plt.figure()
            var_name (str): label for the x-axis
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)
        eqstr = f"{self.equation}"
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(eqstr)
        return


class StateVariable(ss.BaseArr):
    """
    Analogous to starsim's 'Result' class, but here used to store a model "state"
    variable. In practice, it behaves like a NumPy array with extra metadata.

    Args:
        module (str): the name of the parent module
        name (str): the name of this state variable
        shape (int/tuple): the shape of the state array
        dtype (type): the dtype to use for this state variable
        scale (bool): whether or not values scale with population size
        values (arr): optionally prepopulate the array with values
    """

    def __init__(self, module=None, name=None, shape=None, dtype=float, scale=True, values=None):
        # Metadata
        self.module = module
        self.name = name
        self.scale = scale
        self.dtype = dtype
        self.shape = shape
        self.values = values
        self.init_values()
        return

    def __repr__(self):
        modstr = f"{self.module}." if self.module else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        return f"{cls_name}({modstr}{self.name}):\narray{arrstr}"

    def init_values(self):
        """Initialize the array contents if not already set."""
        if self.values is None:
            if self.shape is not None:
                self.values = np.zeros(shape=self.shape, dtype=self.dtype)
            else:
                # If no shape or values are provided, default to an empty array
                self.values = np.array([], dtype=self.dtype)
        else:
            # Ensure it's an array of the right dtype
            self.values = np.array(self.values, dtype=self.dtype)
            if self.shape is None:
                self.shape = self.values.shape
        return

    def to_df(self):
        """
        Convert to a dataframe for convenience.

        Returns:
            df (pd.DataFrame): dataframe with one column named with self.name
        """
        data = sc.objdict()
        data[self.name] = self.values
        df = sc.dataframe.from_dict(data)
        return df


class StateVariables(ss.ndict):
    """
    Essentially a dictionary container for multiple StateVariable objects,
    keyed by their names, with optional shared module label.

    Args:
        module (str / ss.Module): module name or module object
        strict (bool): whether the ndict should disallow new keys after creation
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def __repr__(self, indent=4, head_col=None, key_col=None, **kwargs):
        # For consistency with the new library's style
        return super().__repr__(indent=indent, head_col=head_col, key_col=key_col, **kwargs)

    def append(self, arg, key=None):
        """
        Append or set a StateVariable into this container.

        Args:
            arg: can be a StateVariable, a tuple/list, or a dict
            key (str): optional key
        """
        if isinstance(arg, (list, tuple)):
            state_var = StateVariable(module=self._module, *arg)
        elif isinstance(arg, dict):
            state_var = StateVariable(module=self._module, **arg)
        else:
            state_var = arg

        # Ensure the module is consistent
        if state_var.module != self._module:
            state_var.module = self._module

        super().append(state_var, key=key)
        return

    def to_df(self):
        """
        Merge all state variables into a single dataframe. Each key is a column.

        Returns:
            df (pd.DataFrame): containing all state variables
        """
        dfs = []
        for k, v in self.items():
            if isinstance(v, StateVariable):
                temp_df = v.to_df()
                dfs.append(temp_df.rename(columns={v.name: k}))
        if len(dfs):
            df = sc.dataframe.merge(*dfs, how="outer")
        else:
            df = None
        return df

    def plot(self):
        """
        Plot all state variables in subplots for quick inspection.
        """
        if not len(self):
            print("No state variables to plot.")
            return

        nrows, ncols = sc.getrowscols(len(self))
        fig = plt.figure()
        for i, (k, v) in enumerate(self.items()):
            ax = plt.subplot(nrows, ncols, i + 1)
            if v.values is not None and len(v.values):
                ax.plot(v.values, label=f"{v.name}")
                ax.set_title(k)
                ax.legend()
        plt.tight_layout()
        return fig
