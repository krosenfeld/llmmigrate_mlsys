"""Classes that support 'pre-defined' spatiotemporal profiles as parameters."""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

# If you have a custom defaults file, e.g. typhoidsim, you can keep it:
try:
    import typhoidsim.defaults as tyd
    DEFAULT_GRANULARITY = tyd.default_plot_granularity
except ImportError:  # Fallback if typhoidsim isn't available
    DEFAULT_GRANULARITY = 100


__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern(ss.Module):
    """
    Base class for evaluating a function as a function of an independent
    variable (like age, time, or "agent-space"). Similar in spirit to
    starsim's Dist class, but used for deterministic functional patterns.

    Args:
        equation (str): required; a string defining the pattern as a function of "var"
        pattern_name (str): name for the class of pattern (e.g. "temporal")
        name (str): name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): optional: the sim it belongs to
        module (Module): optional: another module it may belong to
        debug (bool): extra printing or checks
        **kwargs: additional pattern parameters
    """

    def __init__(self, 
                 equation,
                 pattern_name=None,
                 name=None,
                 sim=None,
                 module=None,
                 debug=False,
                 **kwargs):
        super().__init__(name=name)  # If you want to store it as a module
        self.equation = equation
        self.pattern_name = pattern_name
        self.debug = debug

        # Store user parameters
        self.pars = sc.dictobj(kwargs)  # e.g. {'pars': {'a':2, 'b':0}, ...} if relevant

        # Set links
        self.sim = sim
        self.module = module

        # Internal flags, etc.
        self._pars = None  # Used to store local copy of parameters for evaluate()
        self.ready = True
        self.initialized = False

        self.validate_equation()
        self.init()  # Shortcut to complete initialization
        return

    def __repr__(self):
        classname = self.__class__.__name__
        eqstr = f"y={self.equation}, " if self.equation else ""
        return f"{classname}(pattern={eqstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias for self.evaluate() if var is provided."""
        return self.evaluate(var) if var is not None else None

    def disp(self):
        """Return a full display of the object's state"""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the key state of this object."""
        keys = ["equation", "pars", "ready", "initialized"]
        data = {k: getattr(self, k) for k in keys}
        s = f"{self.__class__.__name__}(name={self.name}):"
        for key, val in data.items():
            s += f"\n{key:12s} = {val}"
        if output:
            return data
        else:
            print(s)
            return

    def validate_equation(self):
        """
        Optionally, perform checks that the equation is valid.
        By default, it just ensures the string is non-empty.
        """
        if not isinstance(self.equation, str) or not self.equation.strip():
            raise ValueError("Pattern equation must be a non-empty string.")
        # Additional parsing/validation can be added here if desired
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Reset the equation or update the pattern parameters.

        Examples:
            pattern.set(equation="a + var*b")
            pattern.set(a=3, b=-1)
        """
        if equation:
            self.equation = equation
            self.validate_equation()

        if args and kwargs:
            errormsg = "Supply arguments either via *args or **kwargs, but not both."
            raise ValueError(errormsg)
        elif args:
            # If arguments are positional, map them onto the existing self.pars keys
            if len(args) > len(self.pars):
                errormsg = (f"Too many arguments ({len(args)}) for existing "
                            f"parameters (only have {len(self.pars)} keys).")
                raise ValueError(errormsg)
            for i, arg in enumerate(args):
                key = list(self.pars.keys())[i]
                self.pars[key] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def init(self, trace=None, sim=None, module=None, force=False):
        """
        Initialize the pattern object, linking it to sim or module if provided,
        and set ready/initialized flags.
        """
        if sim is not None:
            self.sim = sim
        if module is not None:
            self.module = module
        if (self.initialized) and not force:
            ss.warn(f"Pattern {self} is already initialized; use force=True to re-init.")
        self.initialized = True
        return self

    def evaluate(self, var):
        """
        Evaluate the equation for the provided domain `var`.
        """
        if var is None:
            return None
        # Copy user-defined patterns from self.pars if needed
        # e.g., user can store 'pars': {'a':3, 'b':1} in self.pars
        locdict = {}
        if "pars" in self.pars and isinstance(self.pars["pars"], dict):
            locdict.update(self.pars["pars"])
        # Insert the special variable var
        locdict["var"] = var

        # Evaluate
        return ne.evaluate(self.equation, local_dict=locdict)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Discretize this pattern from vmin to vmax, returning (x, y) arrays.

        Args:
            vmin (float): start domain
            vmax (float): end domain
            step (float): optional spacing
        """
        if step is None:
            step = float(vmax - vmin) / float(DEFAULT_GRANULARITY)

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # so shape can broadcast in evaluate()

        y = self.evaluate(var)
        return var.ravel(), y.ravel()

    def plot(self, data_kw=None, fig_kw=None, var_name="var"):
        """
        Make a quick plot of the pattern's equation from vmin to vmax.

        data_kw can include "vmin", "vmax", and "step".
        """
        data_kw = sc.mergedicts(data_kw)
        vmin = data_kw.pop("vmin", 0)
        vmax = data_kw.pop("vmax", 128)

        fig = plt.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(vmin=vmin, vmax=vmax, **data_kw)
        plt.plot(x, y, lw=2, label=f"{self.equation}")
        plt.title(str(self))
        plt.xlabel(var_name)
        plt.ylabel("Expression value")
        plt.legend()
        return fig


class StateVariable(ss.BaseArr):
    """
    A starsim.BaseArr-like structure that holds an internal "state variable."

    This can be used similarly to how "ss.Result" is used for storing
    time series, except that it is used for internal variables.

    Args:
        module (str): name or handle to the parent module
        name (str): name of this state variable
        shape (int or tuple): shape of the underlying array
        dtype (data-type): which data type to use
        scale (bool): if True, indicates it scales with population size
        values (array): optional pre-specified array to store
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None,
                 scale=False, values=None, **kwargs):
        # Let BaseArr handle creation of the underlying .values array
        if values is None and shape is not None:
            values = np.zeros(shape=shape, dtype=dtype)

        super().__init__(values=values, **kwargs)
        self.module = module
        self.name = name
        self.scale = scale
        return

    def __repr__(self):
        modstr = f"{self.module}." if self.module else ""
        arrstr = super().__repr__().removeprefix(self.__class__.__name__)
        return f"{self.__class__.__name__}({modstr}{self.name}):\n{arrstr}"

    def to_df(self):
        """Convert solely to a pandas DataFrame for usage elsewhere."""
        df = sc.dataframe({self.name: self.values})
        return df


class StateVariables(ss.ndict):
    """
    A dictionary-like container of StateVariable objects, reminiscent of
    how starsim uses its own ndict for results or modules.

    Example usage:
        stvars = StateVariables(module='my_mod')
        stvars += dict(name='test_var', shape=(100,), dtype=float)

        # or
        myvar = StateVariable(module='my_mod', name='other', shape=(50,))
        stvars.append(myvar)
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable from either a direct object or a dictionary.
        """
        if isinstance(arg, (list, tuple)):
            state_var = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            # e.g., stvars.append({"name":"foo", "shape":(100,)})
            state_var = StateVariable(module=self._module, **arg)
        else:
            state_var = arg

        # Ensure the module is correct
        if state_var.module != self._module:
            state_var.module = self._module

        super().append(state_var, key=key)
        return

    def to_df(self):
        """
        Optionally create a DataFrame with each state variable as columns.
        (Requires consistent lengths if the user tries to unify them in one DF.)
        """
        # Just an example, only merges variables of the same length
        keys = []
        arrays = []
        for k, stvar in self.items():
            if len(stvar.values.shape) == 1:
                keys.append(stvar.name)
                arrays.append(stvar.values)
        if not arrays:
            return None
        df = sc.dataframe(columns=keys)
        length = len(arrays[0])
        for stv, nm in zip(arrays, keys):
            if len(stv) == length:
                df[nm] = stv
        return df

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """Placeholder for optional multi-plot logic if needed."""
        pass


# ------------------------------------------------------------------------------
#
#  If desired, other pattern or equation classes can go below. E.g.:
#
# class LinearPattern(Pattern):
#     def __init__(self, a=1, b=0, **kwargs):
#         eqn = "a*var + b"
#         super().__init__(equation=eqn, **kwargs)
#         self.pars['pars'] = dict(a=a, b=b)
#
# class PolynomialPattern(Pattern):
#     ... etc.
#
# ------------------------------------------------------------------------------