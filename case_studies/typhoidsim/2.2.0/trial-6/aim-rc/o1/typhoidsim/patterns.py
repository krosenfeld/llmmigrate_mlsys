# patterns.py

"""
Classes that support introducing 'pre-defined' spatiotemporal profiles as
parameters. These patterns can be based on a callable or on data.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


# A default granularity for plotting if not otherwise specified
DEFAULT_PLOT_GRANULARITY = 200


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Conceptually similar to
    starSim's distribution classes, but specialized to evaluate an expression
    rather than draw random numbers.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of "var" (e.g. "a + var*b").
        pattern_name (str): the name for this class of pattern (e.g. "temporal").
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure").
        sim (ss.Sim): optionally specify the sim to use as input to callable parameters.
        module (ss.Module): optionally specify the module to use as input to callable parameters.
        debug (bool): whether to print debug information.
        kwargs (dict): parameters of the pattern, stored in self.pars.

    **Examples**::

        pattern = Pattern(equation="a + var*b", a=2, b=0)
        res = pattern(var=np.linspace(0,10,50))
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
        # Main inputs
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.sim = sim
        self.module = module
        self.debug = debug

        # Store parameters
        self.pars = sc.dictobj(kwargs)  # The user-defined kwarg parameters
        self._pars = None  # Validated and transformed (if necessary)

        # Extra metadata/usage
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False

        # Perform any validation or other initialization steps
        self.initialize()

    def __repr__(self):
        """String representation of the Pattern object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eqstr = f"y={self.equation}, " if self.equation else ""
        return f"{classname}({tracestr}, {eqstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the object's current state, including parameters and equation.

        Args:
            output (bool): Whether to return the data instead of printing.

        Returns:
            dict or None: The dictionary of state values if output=True; otherwise None.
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
        Perform checks on the user-supplied equation, if desired.

        Currently a no-op, but can be extended if needed (e.g., to parse or
        validate advanced expressions).
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more pattern parameters.

        Args:
            equation (str): If supplied, update the equation.
            *args: Positional args that update existing keys in self.pars in order.
            **kwargs: Keyword args that update self.pars by name.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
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
        Initialize the pattern object with optional references to trace, module, or sim.

        Args:
            trace (str): Optional path to store usage metadata.
            module (ss.Module): For link to a module object.
            sim (ss.Sim): For link to a sim object.
            force (bool): If True, re-initialize even if already initialized.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Attach to a Sim object, only overwriting the existing one if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Attach to a Module object, only overwriting the existing one if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation at points given by var.

        Args:
            var (int/float/array): Domain where the expression will be evaluated.

        Returns:
            ndarray: The computed array of values after evaluating self.equation.
        """
        # Copy parameters to a local dict
        loc_dict = sc.mergedicts(self.pars, {'var': var})
        # Evaluate
        out = ne.evaluate(self.equation, local_dict=loc_dict)
        return out

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate discrete data for plotting or inspection.

        Args:
            vmin (float): Minimum value for var.
            vmax (float): Maximum value for var.
            step (float): The step size; computed if not provided.

        Returns:
            (xvals, yvals): 1D arrays of domain and computed values.
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # Broadcasting friendly shape
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern.

        Args:
            data_kw (dict): Passed to generate_data().
            fig_kw (dict): Passed to plt.figure().
            var_name (str): Label for the x-axis.
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name if var_name else "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return


class StateVariable(np.ndarray):
    """
    Represents an internal state variable for a model or module.

    It is conceptually similar to starSim's Results array but does not necessarily
    map one-to-one with final outputs. Inherits from np.ndarray.

    Args:
        module (str): The name of the parent module (if any) for display.
        name (str): The name of this state variable.
        shape (tuple): The shape of the resulting array.
        dtype (type): The numpy dtype.
        scale (bool): Whether to scale this state variable by population size (if relevant).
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
        return f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)

    def __array_wrap__(self, obj, **kwargs):
        # Ensure scalar results stay as scalars
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert state variable to a pandas DataFrame.

        Returns:
            pd.DataFrame: single-column dataframe with column name = self.name.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    An ndict container holding multiple StateVariable objects.

    In typical usage, each entry is a StateVariable that has a name
    and optional reference to a parent module.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)

    def append(self, arg, key=None):
        """
        Append a new StateVariable (or dict/tuple that can be turned into one)
        to this container.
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
        Convert all StateVariable objects into a single DataFrame with columns
        for each variable name. Currently not implemented (placeholder).
        """
        # Potentially gather each .to_df() and merge columns
        pass

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Placeholder for a collective plot of all state variables.
        """
        pass
