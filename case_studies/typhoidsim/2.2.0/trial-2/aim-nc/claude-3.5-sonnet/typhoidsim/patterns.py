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


class Pattern(ss.BasePars):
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
    """

    def __init__(self, equation, pattern_name=None, name=None, sim=None, module=None, debug=False, **kwargs):
        super().__init__()
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if not hasattr(self, 'trace') else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        return self.evaluate(var) if var is not None else None

    def validate_equation(self):
        pass

    def set(self, *args, equation=None, **kwargs):
        """Set (change) the equation of this pattern, or its parameters"""
        if equation:
            self.equation = equation
            self.validate_equation()
        if args and kwargs:
            raise ValueError(f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})")
        elif args:
            parkeys = list(self.pars.keys())
            kwargs.update({parkeys[i]: arg for i, arg in enumerate(args)})
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern"""
        if hasattr(self, 'initialized') and self.initialized and not force:
            ss.warn(f"Pattern {self} is already initialized, use force=True if intentional")
        
        self.link_sim(sim)
        self.link_module(module)
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the simulation object"""
        if (not hasattr(self, 'sim') or not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the module object"""
        if (not hasattr(self, 'module') or not self.module or overwrite) and module is not None:
            self.module = module
        return