"""
Define classes that allow introducing 'pre-defined' spatiotemporal
profiles as parameters. These patterns can be based on a callable
or on data; they use numexpr for efficient expression evaluation.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss


__all__ = ["Pattern", "StateVariable", "StateVariables"]

DEFAULT_PLOT_GRANULARITY = 128  # Used for generating default plotting data


class Pattern:
    """
    Base class for evaluating an expression as a function of an independent
    variable (e.g., time or age). Similar to how starsim typically handles
    dynamic parameters, but specialized for arbitrary user-supplied equations.

    Args:
        equation (str): A string defining the pattern via the variable ``var``.
            For example, "a + b*var".
        pattern_name (str): An optional descriptive name (e.g., 'temporal')
        name (str): A short, human-readable name for this instance
        sim (Sim): Link to a starsim Sim; assigned via link_sim()
        module (Module): Link to the relevant module; assigned via link_module()
        debug (bool): If True, print debug statements
        kwargs (dict): Additional user-defined parameters, stored under ``self.pars``

    Examples:
        pattern = Pattern(
            equation="a + b*var",
            a=2,
            b=0
        )
        res = pattern(var=my_array_of_values)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name=None,
        sim=None,
        module=None,
        debug=False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # Storing user-defined keyword args
        self.module = module
        self.sim = sim
        self.debug = debug

        # Internal tracking
        self._pars = None
        self.trace = None
        self.ready = True
        self.initialized = False

        # Immediately validate and initialize
        self.validate_equation()
        self.initialize()
        return

    def __repr__(self):
        """ Custom display to show state of the object. """
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eqstr = f"y={self.equation}, " if self.equation else ""
        string = f"{classname}({tracestr}, {eqstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """ Alias for self.evaluate(var). """
        if var is not None:
            return self.evaluate(var)
        else:
            return None

    def disp(self):
        """ Print or return a full display of this object. """
        return sc.pr(self)

    def show_state(self, output=False):
        """ Show the internal state of the object. """
        keys = ["equation", "pars", "ready"]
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
        Check that the equation is well-formed for numexpr evaluation.
        Additional logic can be added if desired.
        """
        # As a minimal check, ensure it's not empty:
        if not self.equation or not isinstance(self.equation, str):
            errormsg = f"'equation' must be a non-empty string; got {self.equation}"
            raise ValueError(errormsg)
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Change the equation of this pattern, or one or more of its parameters.

        Examples:
            pattern.set(equation="a + b*var")
            pattern.set(a=2, b=0.1)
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
        Set up references to the sim and module, and mark as initialized.
        Typically invoked automatically via __init__().
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if overriding."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """ Assign sim to self if not already assigned (overwrite iff requested). """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """ Assign module to self if not already assigned (overwrite iff requested). """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the expression for the given domain (var). The variable
        must be referenced in the equation as 'var'.
        """
        # Convert user parameters into a local dict that also includes var
        local_dict = sc.dcp(self.pars)
        local_dict["var"] = var

        # Evaluate using numexpr
        result = ne.evaluate(self.equation, local_dict=local_dict)
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate synthetic data for plotting. Typically used for 1D slices.

        Args:
            vmin (float): Minimum value of var.
            vmax (float): Maximum value of var.
            step (float): Step size; defaults to (vmax - vmin) / DEFAULT_PLOT_GRANULARITY.
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        # Insert a new axis so that var is "2D" for any broadcasting that might occur
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """ Plot the equation-based pattern. """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, lw=2)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(self.equation)
        plt.grid(True)
        return plt.gca()


class StateVariable(np.ndarray):
    """
    Similar to a starsim.results.Result, but used for direct internal states
    (model variables) rather than final outputs. In some models, these may map
    1:1 with the final results, but not always. Subclass of np.ndarray so that
    it behaves like a numeric array while retaining metadata.

    Args:
        module (str): Name of the associated module
        name (str): Name of this state variable
        shape (int/tuple): The shape of the array
        dtype (numpy dtype): The dtype (e.g., float, int)
        scale (bool): Whether or not it scales with population size
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=True):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        super_repr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{super_repr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", True)
        return

    def __array_wrap__(self, obj, **kwargs):
        """
        Numpy calls this for operations on arrays. If the result is a scalar,
        just return that scalar; otherwise, return the array.
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert this state variable into a Pandas DataFrame. Columns = [self.name].
        """
        return sc.dataframe({self.name: self}).reset_index(drop=True)


class StateVariables(ss.ndict):
    """
    An ndict of StateVariable objects, each representing an internal model state.

    Args:
        module (str): The name of the module to which these state variables belong
        strict (bool): If True, disallow new keys from being added after creation
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)

    def append(self, arg, key=None):
        """
        Append a new state variable. 'arg' can be (list/tuple), dict, or an already-
        created StateVariable.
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
        Aggregate all state variables into a single DataFrame with columns
        named after each variable.
        """
        data = {}
        for k, v in self.items():
            data[k] = np.asarray(v)
        df = sc.dataframe(data)
        return df

    def __repr__(self, *args, **kwargs):
        """
        Use the default ndict representation, but keep track of the associated module.
        """
        initial = f"StateVariables(module={self._module}):\n"
        return initial + super().__repr__(*args, **kwargs)

    def plot(self, keys=None, fig_kw=None, plot_kw=None):
        """
        Optionally plot one or more StateVariables. If 'keys' is not specified,
        plot all. Each variable is plotted vs index on its own axis.
        """
        fig_kw = sc.mergedicts(fig_kw)
        plot_kw = sc.mergedicts(dict(lw=2), plot_kw)

        if keys is None:
            keys = list(self.keys())

        nvars = len(keys)
        fig = plt.figure(**fig_kw)
        for i, k in enumerate(keys):
            ax = plt.subplot(nvars, 1, i + 1)
            y = self[k]
            x = np.arange(len(y))
            ax.plot(x, y, **plot_kw)
            ax.set_title(k)
            ax.grid(True)
        plt.tight_layout()
        return fig