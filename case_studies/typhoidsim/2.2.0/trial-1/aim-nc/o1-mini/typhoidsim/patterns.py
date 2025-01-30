
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl
import warnings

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
        pattern = Pattern("a + var * b",
                          pars={'a': 2, 'b': 0})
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
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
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
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern" and self.equation is not None:
            pttrnstr = f"y={self.equation}, "
        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object."""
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
        # TODO: Perform basic checks that the equation is well-formed.
        # Refer to numexpr documentation for supported operations.
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both "
                    f"(args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        raise ValueError(
                            f"Too many positional arguments provided. Expected at most {len(parkeys)}."
                        )
        if kwargs:
            self.pars.update(kwargs)
            # self.process_pars(call=False)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern."""
        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, use force=True if intentional"
            )
            warnings.warn(msg)  # Replaced ss.warn with warnings.warn

        # Handle the sim and module
        self.link_sim(sim, overwrite=False)
        self.link_module(module, overwrite=False)
        # self.process_pars(call=False)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the simulation object."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the module."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time or age. It can be a
        single number, a numpy.ndarray, or a pandas Series.
        """
        if 'pars' not in self.pars:
            raise KeyError("Parameter 'pars' is missing in self.pars.")
        self._pars = sc.cp(self.pars['pars'])
        self._pars['var'] = var
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except Exception as e:
            raise ValueError(f"Error evaluating equation: {e}")
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting or analysis.

        NOTE: The variable name in the equation expression should be named 'var'.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern."""
        data_kw = data_kw or {}
        fig_kw = fig_kw or {}
        pl.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        pl.show()
        return


class StateVariable(np.ndarray):
    """
    A structure that holds an internal state of our system (i.e., module)
    prior to any transformations for output.
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=np.float64, scale=None):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if self.module is not None else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(cls_name, '', 1)
        out = f"{cls_name}({modulestr}{self.name}):\n{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def __array_wrap__(self, obj, **kwargs):
        if obj.shape == ():
            return obj[()]
        return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Convert the StateVariable to a pandas DataFrame."""
        return sc.dataframe({self.name: self})


class StateVariables(dict):
    """
    A dictionary-like structure to hold multiple StateVariable instances.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if hasattr(module, 'name'):
            module = module.name
        self._module = module
        self.strict = strict
        return

    def append(self, arg, key=None):
        """
        Append a StateVariable to the collection.

        Args:
            arg (StateVariable or dict or list/tuple): The StateVariable to add or its parameters.
            key (str, optional): The key under which to store the StateVariable.
        """
        if isinstance(arg, (list, tuple)):
            if len(arg) >= 2:
                name, array = arg[0], arg[1]
                state_variable = StateVariable(self._module, name=name, shape=array.shape, dtype=array.dtype)
                state_variable[:] = array
            else:
                raise ValueError("List or tuple must have at least two elements: (name, array)")
        elif isinstance(arg, dict):
            name = arg.get('name')
            array = arg.get('array') or arg.get('shape')
            if name and array is not None:
                state_variable = StateVariable(self._module, name=name, shape=array.shape, dtype=array.dtype)
                state_variable[:] = array
            else:
                raise ValueError("Dictionary must contain 'name' and 'array' or 'shape' keys.")
        elif isinstance(arg, StateVariable):
            state_variable = arg
        else:
            raise TypeError("Unsupported type for append. Must be StateVariable, dict, or list/tuple.")

        if state_variable.module != self._module:
            state_variable.module = self._module

        if key is None:
            if state_variable.name is None:
                raise ValueError("StateVariable must have a name if key is not provided.")
            key = state_variable.name

        self[key] = state_variable
        return

    def to_df(self):
        """Convert all StateVariables to a single pandas DataFrame."""
        df_dict = {key: var for key, var in self.items()}
        return sc.dataframe(df_dict)

    def __repr__(self):
        """Custom representation of StateVariables."""
        return f"StateVariables(module={self._module}, variables={list(self.keys())})"

    def plot(self):
        """Plot all StateVariables."""
        fig, ax = pl.subplots(len(self), 1, figsize=(10, 5 * len(self)))
        if len(self) == 1:
            ax = [ax]
        for a, (key, var) in zip(ax, self.items()):
            a.plot(var)
            a.set_title(f"{key}: {var.equation if hasattr(var, 'equation') else 'State Variable'}")
            a.set_xlabel("var")
            a.set_ylabel(var.name)
        pl.tight_layout()
        pl.show()
        return


## ----------------- Vignettes of Data Classes --------------------------- ####
# The following classes are examples and are commented out.
# They can be uncommented and modified as needed.

# from dataclasses import dataclass, field

# @dataclass
# class Equation:
#     equation: str = field(
#         metadata={
#             "label": "Equation as a string",
#             "doc": "The equation in a format that can be interpreted by numexpr."
#         }
#     )
#     pars: dict = field(
#         default_factory=dict,
#         metadata={
#             "label": "Parameters for this equation passed in a dictionary.",
#             "doc": "List of parameters and their meanings."
#         }
#     )
#
#     def evaluate(self, var):
#         """
#         Generate a discrete representation of the equation for the domain
#         represented by ``var`` (or x).
#
#         The argument ``var`` can represent time or age. It can be a
#         single number, a numpy.ndarray, or a pandas Series.
#         """
#         return ne.evaluate(self.equation, local_dict=self.pars)
#
#
# @dataclass
# class Linear(Equation):
#     """
#     A linear equation of the form: result = a * var + b
#     """
#     equation: str = field(
#         default="a * var + b",
#         metadata={
#             "label": "Linear Equation",
#             "doc": ":math:`result = a * var + b`"
#         }
#     )
#     pars: dict = field(
#         default_factory=lambda: {"a": 1.0, "b": 0.0},
#         metadata={
#             "label": "Parameters of a linear function",
#             "doc": "Parameters 'a' and 'b' for the linear equation."
#         }
#     )
