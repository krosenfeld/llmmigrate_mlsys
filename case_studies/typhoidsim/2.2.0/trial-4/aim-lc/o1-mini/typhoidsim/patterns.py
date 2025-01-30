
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


class Pattern(ss.FloatArr):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution classes,
    expanded in functionality.

    Args:
        equation (str): required; a string defining the pattern as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): the sim to use as input to callable parameters
        module (Module): the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern

    **Examples**::

        pattern = ss.Pattern("a + var * b",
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
        # Initialize as FloatArr with an initial empty array
        super().__init__(np.zeros(0), dtype=ss_float_)
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.module = module
        self.sim = sim
        self.debug = debug
        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
        self._pars = None  # Validated and transformed parameters
        self.trace = None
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
        if var is not None:
            return self.evaluate(var)
        return self

    def evaluate(self, var):
        """
        Generate a discretised representation of the equation for the domain
        represented by ``var``.
    
        The argument ``var`` can represent time, or age. It can be be a
        single number, a numpy.ndarray or pandas series???
        """
        self._pars = sc.cp(self.pars['pars'])  # Deep copy parameters
        self._pars['var'] = var  # Add the variable to parameters
        evaluated = ne.evaluate(self.equation, local_dict=self._pars)
        self[:] = evaluated  # Update the FloatArr with the evaluated values
        return self

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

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


class StateVariable(ss.FloatArr):
    """
    This class is identical to Results, but named to something more generic,
    so it can be used in different parts of the code and still make sense
    from a code-readability perspective. The concept of Results
    does not necessarily align with the internal-state of a model.
    A results array may have outputs that are a transformed version of the
    internal 'state variables' and as such ideally we don't want them to be used
    directly. A Results array *can* also map one-to-one to one of the internal
    state variables, but this is not always guaranteed.
    
    This is a structure that holds an internal state of our system (ie, module)
    prior to any transformations for output.
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=None):
        # Initialize as FloatArr with the given shape and dtype
        super().__init__(np.zeros(shape=shape), dtype=ss_float_)
        self.name = name
        self.module = module
        self.scale = scale
        return

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def to_df(self):
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    Container for holding multiple state variables within a module.
    """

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
        """
        Convert all state variables to a single DataFrame.
        Each column corresponds to a state variable.
        """
        data = {k: v.to_df()[k] for k, v in self.items()}
        df = sc.dataframe.from_dict(data)
        return df

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Plot all state variables.
        """
        for k, v in self.items():
            v.plot()
        plt.show()
        return
