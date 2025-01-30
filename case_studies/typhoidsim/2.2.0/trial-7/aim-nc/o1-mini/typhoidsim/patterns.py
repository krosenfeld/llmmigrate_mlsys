
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    can be expanded in functionality.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): flag for debugging
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = Pattern("a + var * b",
                          pars={'a':2, 'b': 0})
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
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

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

    def set(self, *args, equation=None, **kwargs):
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
                    if i >= len(parkeys):
                        raise ValueError(f"Too many positional arguments provided. Expected {len(parkeys)}.")
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
            # self.process_pars(call=False)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern, linking sim and module."""

        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, use force=True if intentional"
            )
            ss.warn(msg)

        # Handle the sim and module links
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)
        # self.process_pars(call=False)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the simulation object, optionally overwriting existing link."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the module object, optionally overwriting existing link."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, or age. It can be a
        single number or a numpy.ndarray.
        """
        if 'pars' in self.pars:
            self._pars = sc.cp(self.pars['pars'])
        else:
            self._pars = sc.cp(self.pars)
        self._pars['var'] = var
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except ne.NecompilerError as e:
            ss.error(f"Error evaluating equation: {e}")
            raise
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        NOTE: The variable name of the actual independent variable
        in the equation expression should be named var
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        # var = var[np.newaxis, :]  # Removed to ensure compatibility

        y = self.evaluate(var)
        return var, y  # Return as 1D arrays

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern"""
        data_kw = data_kw or {}
        fig_kw = fig_kw or {}
        pl.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        pl.tight_layout()
        pl.show()
        return


class StateVariable(np.ndarray):
    """
    This class is identical to Results, but named to something more generic,
    so it can be used in different parts of the code and still make sense
    from a code-readability perspective. The concept of Results
    does not necessarily align with the internal-state of a model.
    A results array may have outputs that are a transformed version of the
    internal 'state variables' and as such ideally we don't want them to be used
    directly. A Results array *can* also map one-to-one to one of the internal
    state variables, but this is not always guaranteed.

    This is a structure that holds an internal state of our system (i.e., module)
    prior to any transformations for output.
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
        if shape is None:
            raise ValueError("Shape must be provided for StateVariable.")
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(cls_name, '', 1)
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
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        return sc.dataframe({self.name: self})


class StateVariables(ss.Dict):  # Updated inheritance to ss.Dict for starsim v2.2.0

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self._module = module  # Changed to a private attribute
        super().__init__(*args, **kwargs)
        return

    def append(self, arg, key=None):
        if isinstance(arg, (list, tuple)):
            if len(arg) < 2:
                raise ValueError("StateVariable requires at least a name and shape.")
            name, shape = arg[0], arg[1]
            params = {'name': name, 'shape': shape, 'module': self._module}
            if len(arg) > 2:
                params.update(arg[2:])
            state_variable = StateVariable(**params)
        elif isinstance(arg, dict):
            state_variable = StateVariable(module=self._module, **arg)
        elif isinstance(arg, StateVariable):
            state_variable.module = self._module
            state_variable.name = arg.name if arg.name else key
        else:
            raise TypeError("Unsupported type for appending to StateVariables.")
        super().append(state_variable, key=key)
        return

    def to_df(self):
        data = {var.name: var for var in self.values()}
        return sc.dataframe(data)

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        pl.figure()
        for var in self.values():
            pl.plot(var, label=var.name)
        pl.legend()
        pl.title(f"State Variables for Module: {self._module}")
        pl.xlabel("Index")
        pl.ylabel("Value")
        pl.tight_layout()
        pl.show()
        return
