
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    and expanded for compatibility with starsim v2.2.0.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): if True, enables debug mode
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = Pattern("a + var * b", pars={'a': 2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation: str,
        pattern_name: str = None,
        name: str = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters

        # History and random state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        string = f"Pattern({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object"""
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
        # TODO: perform some basic checks that the equation is well formed?
        # See: https://github.com/pyparsing/pyparsing/blob/master/examples/fourFn.py
        # Numexpr 2.8.5 added stricter checks on which operators can be used
        # See: https://github.com/pydata/numexpr/issues/442
        pass

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters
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
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise ValueError("Not enough parameter keys to assign positional arguments.")
        if kwargs:
            self.pars.update(kwargs)
            # self.process_pars(call=False)
        return

    def initialize(self, trace=None, module: ss.Module = None, sim: ss.Sim = None, force: bool = False):
        """Calculate the starting seed and initialize dependencies"""

        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, use force=True if intentional"
            )
            ss.logger.warning(msg)

        # Handle the sim and module links
        self.link_sim(sim, overwrite=True)
        self.link_module(module, overwrite=True)
        # self.process_pars(call=False)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """Link the simulation object, optionally overwriting existing link"""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """Link the module object, optionally overwriting existing link"""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretised representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time or age. It can be a
        single number, a numpy.ndarray, or similar iterable.
        """
        if 'pars' not in self.pars:
            raise KeyError("Parameter 'pars' is missing from the pattern parameters.")
        self._pars = sc.cp(self.pars['pars'])
        self._pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data over a specified range for plotting or analysis.

        NOTE: The variable name of the actual independent variable
        in the equation expression should be named 'var'.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var.reshape(1, -1)

        y = self.evaluate(var)
        return var.flatten(), y.flatten()

    def plot(self, data_kw=None, fig_kw=None, var_name: str = None):
        """Plot the pattern"""
        fig_kw = fig_kw or {}
        data_kw = data_kw or {}
        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return


class StateVariable(np.ndarray):
    """
    A generic state variable class that holds the internal state of a module
    before any transformations for output. Inherits from numpy.ndarray.

    Args:
        module (str): Name of the module this state variable belongs to
        name (str): Name of the state variable
        shape (tuple): Shape of the array
        dtype (data-type): Desired data-type for the array
        scale (float): Scaling factor for the state variable
    """

    def __new__(cls, module: str = None, name: str = None, shape: tuple = (0,), dtype=None, scale: float = 1.0):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(f"{cls_name}(", "").rstrip(")")
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, obj, context=None, **kwargs):
        if obj.shape == ():
            return obj.item()
        else:
            return super().__array_wrap__(obj, context, **kwargs)

    def to_df(self):
        """Convert the state variable to a pandas DataFrame"""
        import pandas as pd
        return pd.DataFrame({self.name: self * self.scale})


class StateVariables(ss.utils.NDict):
    """
    Container for multiple StateVariable instances, associated with a specific module.

    Args:
        module (str): Name of the module to which these state variables belong
        strict (bool): If True, enforces type constraints on inserted items
        *args: Variable length argument list
        **kwargs: Arbitrary keyword arguments
    """

    def __init__(self, module: str, strict: bool = True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        self._module = module if isinstance(module, str) else getattr(module, 'name', 'unknown_module')
        return

    def append(self, arg, key: str = None):
        """Append a new StateVariable to the collection"""
        if isinstance(arg, (list, tuple)):
            if len(arg) >= 2:
                name, shape = arg[:2]
                state_variable = StateVariable(module=self._module, name=name, shape=shape)
            else:
                raise ValueError("List or tuple arguments must have at least (name, shape).")
        elif isinstance(arg, dict):
            name = arg.get('name', None)
            shape = arg.get('shape', None)
            if name is None or shape is None:
                raise ValueError("Dictionary arguments must include 'name' and 'shape'.")
            state_variable = StateVariable(module=self._module, name=name, shape=shape, **arg)
        elif isinstance(arg, StateVariable):
            state_variable = arg
            if state_variable.module != self._module:
                state_variable.module = self._module
        else:
            raise TypeError("Unsupported type for appending to StateVariables.")
        super().append(state_variable, key=key)
        return

    def to_df(self):
        """Convert all state variables to a single pandas DataFrame"""
        import pandas as pd
        data = {var.name: var * var.scale for var in self.values()}
        return pd.DataFrame(data)

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """Plot all state variables"""
        import matplotlib.pyplot as plt
        df = self.to_df()
        df.plot()
        plt.title(f"State Variables for Module '{self._module}'")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.show()
        return
