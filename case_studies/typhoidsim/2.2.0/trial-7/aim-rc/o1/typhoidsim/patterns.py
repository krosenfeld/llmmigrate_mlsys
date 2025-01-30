"""
Classes that support introducing 'pre-defined' spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data, and are structured
to be compatible with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]

# Define a default resolution for plotting
DEFAULT_PLOT_GRANULARITY = 50


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable, e.g. age or time (sometimes called "agent-space").
    Conceptually similar to starsim's Dist, but specialized for
    explicit parametric equations rather than random draws.

    Args:
        equation (str): required; a string defining the pattern as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): if relevant, the Sim object to link for context
        module (ss.Module): if relevant, the starsim module to link for context
        debug (bool): if True, print extra debug information
        kwargs (dict): parameters of the pattern

    Example:
        pattern = ss.Pattern("a + var * b", pars={'a':2, 'b':0})
        res = pattern(var)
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
        self.pars = sc.dictobj(kwargs)  # user-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # store/transform pattern parameters if needed

        # Flags for initialization state
        self.trace = None
        self.ready = True
        self.initialized = False

        # Optionally validate the equation
        self.validate_equation()

        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        desc = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return desc

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

    def disp(self):
        """Return a pretty (multiline) representation of the pattern."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object."""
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
        Basic checks that the equation is well-formed.
        Currently minimal; can be expanded or omitted if not required.
        """
        # Potentially parse or check operators here if desired.
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Resets the equation or one or more of its parameters.
        Example usage:
            pattern.set(equation="2 + var", a=2, b=3)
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
                # Convert from positional args to named, if needed
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        (Re-)initialize the Pattern. Typically used if you have changed the
        equation or parameters and want to ensure it references the right
        sim or module context.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional."
            ss.warn(msg)

        # Link the sim if provided
        self.link_sim(sim)
        self.link_module(module)

        # Mark as ready
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Attach a Sim object if relevant."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Attach a starsim Module if relevant."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern at the given points, var.
        The pattern expression can reference 'var', plus any
        named parameters in self.pars['pars'] (if present).
        """
        # If the user placed parameters under a 'pars' key:
        #   e.g. pattern = Pattern("a + var * b", pars={'a':2, 'b':0})
        #   then you can do:
        if "pars" in self.pars:
            self._pars = sc.dcp(self.pars["pars"])
        else:
            self._pars = {}

        # Insert 'var' so the equation can reference it
        self._pars["var"] = var

        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate x, y points for plotting the pattern. The independent
        variable is from vmin to vmax, with step automatically chosen
        if not supplied.

        The 'evaluate' method is used with the domain computed below.

        Returns:
            var.flat, y.flat
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern for quick visualization.
        data_kw can adjust (vmin, vmax, step).
        """
        plt.figure(**(fig_kw or {}))
        x, y = self.generate_data(**(data_kw or {}))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return


class StateVariable(np.ndarray):
    """
    A thin wrapper around a NumPy array to represent a "State Variable" in
    a model. Conceptually similar to starsim's "Result" or "Arr", but
    used for internal states rather than final results.

    Attributes:
        module (str): name or reference of the module associated with this array
        name (str): descriptive name for the array
        scale (bool): if True, indicates this variable should be scaled by e.g. population

    Example:
        arr = StateVariable(module='mysys', name='internal_temp', shape=(100,), dtype=float)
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
        # Remove the leading class name from array representation
        arr_repr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arr_repr}"
        return out

    def __array_finalize__(self, obj):
        """Required by NumPy subclassing to copy attributes."""
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, obj, **kwargs):
        """
        For scalars, just return the value.
        Otherwise, preserve the subclass behavior on array ops.
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Simple helper to return this array as a pandas DataFrame."""
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A dictionary-like container for StateVariable objects.
    Similar to starsim's ss.Results but for internal states.

    Args:
        module (ss.Module or str): references the parent module
        strict (bool): passed to ss.ndict
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        # Force the data type to be StateVariable
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable to the container. Accepts either a raw
        StateVariable, or tuple/dict values for constructing one.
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
        Combine StateVariables into a single DataFrame if sizes match, or
        return a dictionary of DataFrames otherwise.
        """
        # Optionally: implement combining logic here if desired.
        pass

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Potential placeholder method for plotting all state variables together.
        """
        # Implement as needed
        pass


# If desired, extra DataClass examples or placeholders can be included here.
# e.g. pseudo-equation classes or specialized transformations.