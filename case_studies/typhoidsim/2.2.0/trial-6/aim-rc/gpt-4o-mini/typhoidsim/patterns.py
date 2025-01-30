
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

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Module):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    can be expanded in functionality.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = Pattern("a + var * b", pars={'a': 2, 'b': 0})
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
        super().__init__(name=name)
        self.equation = equation
        self.pattern_name = pattern_name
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
        """ Custom display to show state of object """
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation is not None else ""
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """ Alias to self.evaluate(var) """
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

    def disp(self):
        """ Return full display of object """
        return sc.pr(self)

    def show_state(self, output=False):
        """ Show the state of the object """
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
        # TODO: perform some basic checks that the equation is well-formed?
        pass

    def set(self, *args, equation=None, **kwargs):
        """ Set (change) the equation of this pattern, or one or more of its parameters """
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
        """ Initialize the pattern """
        if self.initialized and not force:  # Don't warn if we have a partially initialized class
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        # Handle the sim and module
        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """ Shortcut for linking the sim, only overwriting an existing one if overwrite=True """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """ Shortcut for linking the module """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.
        """
        self._pars = sc.cp(self.pars)
        self._pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for the independent variable
        """
        if step is None:
            step = float(vmax - vmin) / 100

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """ Plot the pattern """
        plt.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return


class StateVariable(ss.BaseArr):
    """
    This class is identical to Result, but named to something more generic,
    allowing it to be used in different parts of the code while maintaining readability.
    A state variable holds the internal state of our system (i.e., module)
    prior to any transformations for output.
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        return

    def to_df(self):
        """ Convert to a DataFrame for easier analysis """
        return sc.dataframe({self.name: self})

