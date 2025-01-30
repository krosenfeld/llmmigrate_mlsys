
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

    **Examples**::
        pattern = Pattern("a + var * b",
                          pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name=None,
        name=None,
        sim=None,
        module=None,
        debug=False,
        **kwargs,
    ):
        super().__init__(name=name, module=module, sim=sim)
        self.equation = equation
        self.pattern_name = pattern_name
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
        self.debug = debug
        self.initialized = False
        self.init()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation is not None else ""
        string = f"Pattern({classname}, {pttrnstr}pars={dict(self.pars)})"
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

    def init(self, trace=None, force=False):
        """Initialize the pattern"""
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        self.link_sim(self.sim)
        self.link_module(self.module)
        self.ready = True
        self.initialized = True
        return self

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, or age. It can be a
        single number, a numpy.ndarray or pandas series.
        """
        self.pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self.pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting the pattern

        NOTE: The variable name of the actual independent variable
        in the equation expression should be named var
        """
        step = step if step is not None else float(vmax - vmin) / 100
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


class StateVariable(ss.Result):
    """
    This class is identical to Results, but named to something more generic,
    so it can be used in different parts of the code and still make sense
    from a code-readability perspective. The concept of Results
    does not necessarily align with the internal-state of a model.
    A results array may have outputs that are a transformed version of the
    internal 'state variables' and as such ideally we don't want them to be used
    directly. A Results arrary *can* also map one-to-one to one of the internal
    state variables, but this is not always guaranteed.

    This is a structure that holds an internal state of our system (ie, module)
    prior to any transformations for output.
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=True):
        super().__init__(module=module, name=name, shape=shape, dtype=dtype, scale=scale)
        return


class StateVariables(ss.ndict):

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
        pass

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        pass
