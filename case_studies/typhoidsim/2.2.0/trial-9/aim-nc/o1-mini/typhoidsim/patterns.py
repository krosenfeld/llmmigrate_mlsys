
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


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    and expanded for enhanced functionality.

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (ss.Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (ss.Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): if True, enables debug mode
        kwargs (dict): parameters of the pattern

    **Examples**::
        pattern = Pattern("a + var * b",
                          pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name=None,
        sim: ss.Sim = None,
        module: ss.Module = None,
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
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object"""
        return sc.text.ify(self)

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
        # TODO: perform some basic checks that the equation is well formed?
        # See: https://github.com/pyparsing/pyparsing/blob/master/examples/fourFn.py
        # Numexpr 2.8.5 added stricter checks on which operators can be used
        # See: https://github.com/pydata/numexpr/issues/442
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
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise ValueError(f"Too many positional arguments provided. Expected at most {len(parkeys)}.")
        if kwargs:
            self.pars.update(kwargs)
            # self.process_pars(call=False)
        return

    def initialize(self, trace=None, module: ss.Module = None, sim: ss.Sim = None, force: bool = False):
        """Initialize the pattern with simulation and module contexts"""

        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.error(msg)  # Updated from ss.warn to ss.error for critical messages

        # Handle the sim, module, and slots
        self.link_sim(sim)
        self.link_module(module)
        # self.process_pars(call=False)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """Link the simulation object, optionally overwriting existing link"""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """Link the module object, optionally overwriting existing link"""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, age, or any other relevant dimension.
        It can be a single number or an array-like structure.
        """
        self._pars = sc.objdict(self.pars.copy())
        self._pars['var'] = var
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
            if self.debug:
                ss.debug(f"Evaluating equation '{self.equation}' with var={var} and pars={self.pars}")
            return result
        except Exception as e:
            ss.error(f"Error evaluating equation '{self.equation}': {e}")
            raise

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data points for plotting or analysis based on the equation.

        NOTE: The variable name of the actual independent variable
        in the equation expression should be named 'var'.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flatten(), y.flatten()

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern"""
        fig_kw = fig_kw or {}
        data_kw = data_kw or {}
        pl.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        pl.show()
        return


class StateVariable(np.ndarray):
    """
    A class representing a state variable, inheriting from numpy.ndarray.

    This holds an internal state of the system (i.e., module) prior to any
    transformations for output.
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
        obj = np.zeros(shape=shape, dtype=dtype).view(cls)
        obj.name = name
        obj.module = module
        obj.scale = scale
        return obj

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(f"{cls_name}(", "").rstrip(")")
        out = f"{cls_name}({modulestr}{self.name}):\narray({arrstr})"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, out_arr, context=None):
        if out_arr.shape == ():
            return out_arr.item()
        else:
            return super().__array_wrap__(out_arr, context=context)

    def to_df(self):
        """Convert the state variable to a pandas DataFrame."""
        return sc.objdict({self.name: self})


class StateVariables(ss.Dict):
    """
    A collection of StateVariable objects, inheriting from starsim.Dict.

    Ensures that all state variables belong to the same module for consistency.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if isinstance(module, ss.Module):
            module_name = module.name
        else:
            module_name = str(module)
        self._module = module_name
        return

    def append(self, arg, key=None):
        """Append a new StateVariable to the collection."""
        if isinstance(arg, (list, tuple)):
            if len(arg) < 2:
                raise ValueError("List or tuple must have at least name and data.")
            name, data = arg[0], arg[1]
            state_variable = StateVariable(module=self._module, name=name, shape=data.shape, dtype=data.dtype)
            state_variable[:] = data
        elif isinstance(arg, dict):
            state_variable = StateVariable(module=self._module, **arg)
        elif isinstance(arg, StateVariable):
            state_variable = arg
            state_variable.module = self._module  # Ensure module consistency
        else:
            raise TypeError("Unsupported type for append. Must be list, tuple, dict, or StateVariable.")

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """Convert all state variables to a pandas DataFrame."""
        data = {name: var for name, var in self.items()}
        return sc.objdict(data)

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """Plot all state variables."""
        for name, var in self.items():
            pl.plot(var, label=name)
        pl.legend()
        pl.title(f"State Variables for Module: {self._module}")
        pl.xlabel("Index")
        pl.ylabel("Value")
        pl.show()
        return


## ----------------- Vignettes of  Data Classes --------------------------- ####
# class Equation(DataClass):
#     equation = Field(
#         field_type=str,
#         label="Equation as a string",
#         doc=""" The equation in a format that can be interpreted by numexpr""",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters for this equation passed in a dictionary.",
#         default=lambda: {},
#         doc="""Should be a list of the parameters and their meaning, Traits
#                 should be able to take defaults and sensible ranges from any
#                 traited information that was provided.""",
#     )
#
#     def evaluate(self, var):
#         """
#         Generate a discrete representation of the equation for the domain
#         represented by ``var`` (or x).
#
#         The argument ``var`` can represent time, or age. It can be be a
#         single number, a numpy.ndarray or pandas series???
#         """
#         return ne.evaluate(self.equation, local_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     A linear equation. The idea is that it would be used similarly to ss.Distributions
#     in different modules.
#
#     **Example**::
#
#         class MyModule:
#             ...
#             self.pars = {
#                 'my_parameter': ss.Linear()
#             }
#
#             # Usage
#             my_parameter.evaluate(ti) or my_parameter(ti)
#     """
#
#     equation = Field(
#         label="Linear Equation",
#         default="a * var + b",
#         doc=""":math:`result = a * x + b`""",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters of a linear function",
#         default=lambda: {"a": 1.0, "b": 0.0},
#     )
