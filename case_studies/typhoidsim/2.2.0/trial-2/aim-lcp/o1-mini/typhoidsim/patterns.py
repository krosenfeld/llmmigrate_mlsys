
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


class Pattern(ss.Module):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Can be expanded in functionality
    using Starsim's module system.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): the sim to use as input to callable parameters
        module (Module): the module to use as input to callable parameters
        debug (bool): if True, enable debug mode
        **kwargs (dict): additional parameters for the pattern

    **Examples**::
        pattern = ss.Pattern("a + var * b",
                             pattern_name="linear",
                             name="linear_growth",
                             a=2,
                             b=0)
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name: str = None,
        sim=None,
        module=None,
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(name=name, module=module)
        self.equation = equation
        self.pattern_name = pattern_name
        self.pars = sc.objdict(kwargs)  # The user-defined kwargs
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters

        # Initialize the pattern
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

    def show_state(self, output: bool = False):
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
        Perform basic validation on the equation to ensure it is well-formed.
        This can include checking for valid operators, variables, and syntax.
        """
        try:
            # Attempt to parse the equation using numexpr
            ne.NumExpr(self.equation)
        except Exception as e:
            errormsg = f"Invalid equation '{self.equation}': {e}"
            raise ValueError(errormsg)
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            *args (list): positional arguments corresponding to parameters
            equation (str, optional): new equation string
            **kwargs (dict): keyword arguments corresponding to parameters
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

    def initialize(self, trace: str = None, module=None, sim=None, force: bool = False):
        """
        Initialize the pattern by linking it to the sim and module.

        Args:
            trace (str, optional): trace path within the sim
            module (Module, optional): module to link
            sim (Sim, optional): sim to link
            force (bool, optional): whether to force re-initialization
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)
            return self

        # Link to sim and module
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)

        # Validate equation
        self.validate_equation()

        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite: bool = False):
        """
        Shortcut for linking the sim, only overwriting an existing one if overwrite=True.

        Args:
            sim (Sim, optional): sim to link
            overwrite (bool, optional): whether to overwrite existing sim linkage
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite: bool = False):
        """
        Shortcut for linking the module, only overwriting an existing one if overwrite=True.

        Args:
            module (Module, optional): module to link
            overwrite (bool, optional): whether to overwrite existing module linkage
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern based on the provided independent variable.

        Args:
            var (float or array-like): independent variable (e.g., time, age)

        Returns:
            float or np.ndarray: evaluated pattern values
        """
        if not self.initialized:
            errormsg = f"Pattern {self} is not initialized. Call initialize() before evaluating."
            raise RuntimeError(errormsg)

        # Prepare parameters for evaluation
        self._pars = sc.objdict(self.pars)  # Ensure it's an objdict
        self._pars["var"] = var

        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except Exception as e:
            errormsg = f"Failed to evaluate equation '{self.equation}' with var='{var}': {e}"
            raise ValueError(errormsg)

        if self.debug:
            print(f"Evaluating equation '{self.equation}' with var={var}: result={result}")

        return result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate discrete data based on the pattern equation.

        Args:
            vmin (float, optional): minimum value of the independent variable
            vmax (float, optional): maximum value of the independent variable
            step (float, optional): step size for the independent variable

        Returns:
            tuple: (var_values, pattern_values)
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw: dict = None, fig_kw: dict = None, var_name: str = "var"):
        """
        Plot the pattern.

        Args:
            data_kw (dict, optional): keyword arguments for generating data
            fig_kw (dict, optional): keyword arguments for the figure
            var_name (str, optional): label for the independent variable axis
        """
        fig_kw = sc.mergedicts({"figsize": (8, 6)}, fig_kw or {})
        data_kw = sc.mergedicts({}, data_kw or {})

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name)
        plt.ylabel(f"{self.equation}")
        plt.tight_layout()
        plt.show()
        return


class StateVariable(ss.State):
    """
    A generic state variable for a module, used to track internal states.

    Inherits from ss.State to integrate seamlessly with Starsim's state handling.

    Args:
        name (str): the name of the state variable
        module (Module): the module this state variable belongs to
        dtype (data-type): data type of the state variable (default: float)
        default (any, optional): default value for new agents
        label (str, optional): human-readable label for the state variable

    **Examples**::
        state_var = ss.StateVariable(name="exposure_level", module=my_module, dtype=float, default=0.0, label="Exposure Level")
        sim.people.exposure_level = state_var
    """

    def __init__(
        self,
        name: str,
        module=None,
        dtype: type = float,
        default=None,
        label: str = None,
    ):
        super().__init__(name=name, dtype=dtype, default=default, label=label, module=module)
        return

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def to_json(self):
        """Return a dictionary representation of the StateVariable."""
        j = dict(
            classname=self.__class__.__name__,
            name=self.name,
            label=self.label,
            dtype=str(self.dtype),
            values=self.values.tolist(),
        )
        return j
