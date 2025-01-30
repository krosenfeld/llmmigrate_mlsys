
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

__all__ = ["Pattern", "StateVariable", "StateVariables"]

class Pattern(ss.Base):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    can be expanded in functionality.

    Args:
        equation (str): required; a simple string the defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern
    """

    def __init__(self, equation, pattern_name=None, name=None, sim=None, module=None, debug=False, **kwargs):
        super().__init__(name=name, sim=sim, module=module)
        self.equation = equation
        self.pattern_name = pattern_name
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters
        self.initialized = False
        self.init()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}" if self.equation is not None else ""
        string = f"ss.{classname}({pttrnstr}, pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        pattern = None
        if var is not None:
            pattern = self.evaluate(var)
        return pattern

    def validate_equation(self):
        # TODO: perform some basic checks that the equation is well formed?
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
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def init(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern"""
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def evaluate(self, var):
        """
        Generate a discretised representation of the equation for the domain
        represented by ``var``.
        """
        self._pars = sc.dcp(self.pars)
        self._pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting or evaluation.
        """
        if step is None:
            step = float(vmax - vmin) / 100  # default granularity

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
        return


class StateVariable(ss.BaseArr):
    """
    This class is identical to Results, but named to something more generic,
    so it can be used in different parts of the code and still make sense
    from a code-readability perspective.

    Args:
        module (str): the name of the parent module, e.g. 'hiv'
        name (str): the name of this state variable, e.g. 'susceptible'
        shape (int/tuple): the shape of the state variable array
        dtype (type): the data type of the array
        scale (bool): whether or not the state variable scales by population size
    """
    def __init__(self, module=None, name=None, shape=None, dtype=float, scale=True):
        super().__init__(values=np.zeros(shape, dtype=dtype))
        self.name = name
        self.module = module
        self.scale = scale
        return

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        out = f"{cls_name}({modulestr}{self.name}):\narray{self.values}"
        return out

    def to_df(self):
        """Convert to a pandas DataFrame"""
        return sc.dataframe({self.name: self.values})


class StateVariables(ss.ndict):
    """Container for storing state variables"""
    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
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
        """Convert all state variables to a pandas DataFrame"""
        df_dict = {key: sv.to_df() for key, sv in self.items()}
        return sc.dataframe.from_dict(df_dict)

    def plot(self):
        """Plot all state variables"""
        for sv in self.values():
            sv.plot()
        return
