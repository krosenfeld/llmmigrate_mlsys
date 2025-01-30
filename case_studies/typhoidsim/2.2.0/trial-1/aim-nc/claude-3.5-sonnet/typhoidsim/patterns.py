Here's the refactored code updated to work with starsim v2.2.0 while maintaining the same functionality and structure:

```python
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
        pattern = typ.Pattern("a + var * b",
                            pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(self, equation, pattern_name=None, name=None, sim=None, module=None, debug=False, **kwargs):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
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
        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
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
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters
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