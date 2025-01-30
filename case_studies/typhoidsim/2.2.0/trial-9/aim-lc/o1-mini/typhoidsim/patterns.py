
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


class Pattern(sc.prettyobj):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Can be expanded in functionality.
    
    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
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
        equation: str,
        pattern_name: str = None,
        name: str = None,
        sim: "ss.Sim" = None,
        module: "ss.Module" = None,
        debug: bool = False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters

        # History and state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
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
        """
        Validate the equation string to ensure it's well-formed.
        TODO: Implement actual validation logic if necessary.
        """
        # Example validation: Check if 'var' is in the equation
        if "var" not in self.equation:
            errormsg = f"The equation '{self.equation}' does not contain the independent variable 'var'."
            raise ValueError(errormsg)
        # Additional validation can be added here
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.
        
        Args:
            *args: Positional arguments corresponding to parameter values.
            equation (str, optional): New equation string.
            **kwargs: Keyword arguments for parameter values.
        
        Raises:
            ValueError: If both positional and keyword arguments are provided.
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

    def initialize(self, trace: str = None, module: "ss.Module" = None, sim: "ss.Sim" = None, force: bool = False):
        """
        Initialize the Pattern object by linking it to the simulation and module.
        
        Args:
            trace (str, optional): Trace path for the object.
            module (ss.Module, optional): Module to link to.
            sim (ss.Sim, optional): Simulation to link to.
            force (bool): Whether to force initialization even if already initialized.
        """
        if (
            self.initialized is True and not force
        ):  # Don't warn if we have a partially initialized class
            msg = (
                f"Pattern {self} is already initialized, use force=True if intentional"
            )
            ss.warn(msg)

        # Link to sim and module
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: "ss.Sim" = None, overwrite: bool = False):
        """Link the pattern to the simulation."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: "ss.Module" = None, overwrite: bool = False):
        """Link the pattern to the module."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern based on the equation and parameters.
        
        Args:
            var: Independent variable (e.g., time, age) to evaluate the equation against.
        
        Returns:
            np.ndarray: Evaluated pattern values.
        """
        # Prepare parameters for evaluation
        eval_pars = sc.objdict(self.pars)  # Copy parameters
        eval_pars['var'] = var
        y = ne.evaluate(self.equation, local_dict=eval_pars)
        return y

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points for plotting based on the pattern equation.
        
        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size between values.
        
        Returns:
            tuple: Arrays of independent variable and corresponding pattern values.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw: dict = None, fig_kw: dict = None, var_name: str = None):
        """
        Plot the pattern.
        
        Args:
            data_kw (dict, optional): Keyword arguments for data generation.
            fig_kw (dict, optional): Keyword arguments for the figure.
            var_name (str, optional): Label for the independent variable axis.
        
        Returns:
            matplotlib.figure.Figure: The plotted figure.
        """
        fig_kw = sc.mergedicts({"figsize": (8, 6)}, fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y, label=self.name or "Pattern")
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.legend()
        plt.tight_layout()
        return plt.gcf()


class StateVariable(ss.FloatArr):
    """
    This class represents an internal state variable of a module.
    It is identical to `ss.Result` but named to something more generic,
    allowing usage across different parts of the code.

    Args:
        module (str): The name of the parent module.
        name (str): The name of the state variable.
        shape (int/tuple, optional): Shape of the state variable array.
        dtype (np.dtype, optional): Data type of the state variable array.
        scale (bool): Whether the state variable scales with population size.

    **Examples**::
        state_var = ss.StateVariable(module='disease', name='infectious', shape=(100,), dtype=float)
        state_var[:] = 1.0  # Set all agents to infectious
    """

    def __new__(cls, module: str = None, name: str = None, shape: tuple = None, dtype: type = np.float64, scale: bool = True):
        arr = ss.FloatArr.__new__(cls, shape=shape, dtype=dtype, name=name, module=module, scale=scale)
        return arr

    def __repr__(self):
        """Custom display to show state of object"""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = ss.FloatArr.__repr__(self).removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def to_df(self):
        """Convert the state variable to a Pandas DataFrame."""
        return sc.dataframe({self.name: self})
