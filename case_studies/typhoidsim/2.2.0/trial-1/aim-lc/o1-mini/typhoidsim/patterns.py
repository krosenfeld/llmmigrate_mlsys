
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
    variable like age or time, or 'agent-space'. Based on starsim's FloatArr class
    and can be expanded in functionality.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        **kwargs: parameters of the pattern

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
        # Initialize the FloatArr
        super().__init__(name=name, dtype=ss_float, default=np.zeros(1))
        
        self.equation = equation
        self.pattern_name = pattern_name
        self.module = module
        self.sim = sim
        self.debug = debug
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize(trace=None, module=module, sim=sim, force=False)
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def evaluate(self, var):
        """
        Generate a discretised representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, or age. It can be a
        single number, a numpy.ndarray, or a pandas series.
        """
        self._pars = sc.dcp(self.pars)  # Deep copy to avoid side-effects
        self._pars['var'] = var
        y = ne.evaluate(self.equation, local_dict=self._pars)
        return y

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting or analysis.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float): Step size. If None, determined by default plot granularity.

        Returns:
            tuple: (flattened independent variable array, flattened dependent variable array)
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern.

        Args:
            data_kw (dict): Additional keyword arguments for data generation.
            fig_kw (dict): Additional keyword arguments for figure creation.
            var_name (str): Label for the independent variable axis.
        """
        fig_kw = sc.mergedicts({'figsize': (8, 6)}, fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.show()
        return


class StateVariable(ss.FloatArr):
    """
    This class holds an internal state variable of a module before any transformations for output.
    Unlike ss.Results, which is specific to reporting results, StateVariable is generic.

    Args:
        module (str): the name of the parent module, e.g. 'hiv'
        name (str): the name for this state variable.
        shape (int/tuple): shape of the array.
        dtype (:class:`numpy.dtype`): data type of the array.
        scale (bool): whether the state variable scales with population size.

    **Examples**::
        state = ss.StateVariable(module='hiv', name='infectious', shape=(100,))
    """
    
    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=False):
        super().__init__(name=name, dtype=ss_float, default=np.zeros(shape))
        self.module = module
        self.scale = scale
        return

    def __repr__(self):
        """Custom display to show state of object"""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def to_df(self):
        """
        Convert the state variable to a pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame with the state variable.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    Container for multiple StateVariable instances.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
        """
        Append a StateVariable to the container.

        Args:
            arg (list, tuple, dict, StateVariable): The StateVariable to append or data to initialize it.
            key (str or None): Key under which to store the StateVariable.
        """
        if isinstance(arg, (list, tuple)):
            # Expected args: (name, ...)
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            # Expected dict args: {'name': value, ...}
            state_variable = StateVariable(self._module, **arg)
        elif isinstance(arg, StateVariable):
            state_variable = arg
        else:
            raise TypeError(f"Unsupported type for append: {type(arg)}")
        
        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert all state variables to a single pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing all state variables.
        """
        df = sc.objdict()
        for key, state_var in self.items():
            df[key] = state_var
        return sc.dataframe(df)
