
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


class Pattern(ss.Base):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Base class.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = typ.Pattern("a + var * b",
                              pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(self, equation, pattern_name=None, name=None, sim=None, module=None, debug=False, **kwargs):
        super().__init__(name=name, module=module, sim=sim, debug=debug, **kwargs)
        self.equation = equation
        self.pattern_name = pattern_name
        self._pars = sc.dictobj(kwargs)  # The user-defined kwargs
        self.validate_equation()
        self.initialized = False
        self.init()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self._pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        return self.evaluate(var) if var is not None else None

    def validate_equation(self):
        # TODO: perform some basic checks that the equation is well formed?
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args and kwargs:
            errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
            raise ValueError(errormsg)
        elif args:
            parkeys = list(self._pars.keys())
            for i, arg in enumerate(args):
                kwargs[parkeys[i]] = arg
        if kwargs:
            self._pars.update(kwargs)
        return

    def init(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern"""
        if not self.initialized or force:
            self.link_sim(sim)
            self.link_module(module)
            self.initialized = True
        return self

    def evaluate(self, var):
        """
        Generate a discretised representation of the equation for the domain
        represented by ``var``.
        """
        self._pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting the pattern.

        NOTE: The variable name of the actual independent variable
        in the equation expression should be named var
        """
        step = step or float(vmax - vmin) / tyd.default_plot_granularity
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern"""
        plt.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return


class StateVariable(ss.Result):
    """
    StateVariable is a subclass of Result used to represent internal state variables.
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=None):
        super().__init__(module=module, name=name, shape=shape, dtype=dtype, scale=scale)
        return


class StateVariables(ss.ndict):
    """
    Container for storing state variables.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
        """Append a state variable to the container."""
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
        """Convert state variables to a dataframe."""
        return sc.dataframe({sv.name: sv for sv in self.values()})

    def plot(self):
        """Plot state variables."""
        for sv in self.values():
            sv.plot()
        return
