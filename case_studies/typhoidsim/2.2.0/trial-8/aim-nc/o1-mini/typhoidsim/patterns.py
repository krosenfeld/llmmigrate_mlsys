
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
    and expanded in functionality.

    Args:
        equation (str): Required; a simple string that defines the pattern
            as a function of var.
        pattern_name (str, optional): The name for this class of pattern (e.g., "temporal").
        name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim, optional): The simulation instance to use as input to callable parameters.
        module (Module, optional): The module to use as input to callable parameters.
        debug (bool, optional): Debug mode flag.
        **kwargs: Parameters of the pattern.

    **Examples**::
        pattern = Pattern("a + var * b", pars={'a':2, 'b': 0})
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
        self.pars = sc.dictobj(kwargs)  # User-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # History and random state
        self.trace = None  # Path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show the state of the object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern" and self.equation is not None:
            pttrnstr = f"y={self.equation}, "
        string = f"Pattern({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of the object."""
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
        """
        Perform basic checks to ensure the equation is well-formed.
        TODO: Implement checks using pyparsing or similar.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.

        Args:
            *args: Positional arguments for parameters.
            equation (str, optional): New equation string.
            **kwargs: Keyword arguments for parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                raise ValueError(
                    f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                )
            parkeys = list(self.pars.keys())
            for i, arg in enumerate(args):
                kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """Initialize the pattern, linking sim and module if provided."""
        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized, use force=True if intentional"
            )
            ss.logger.warning(msg)  # Updated to use ss.logger

        # Link sim and module
        self.link_sim(sim)
        self.link_module(module)

        # Mark as ready and initialized
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the simulation instance, optionally overwriting existing link."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the module, optionally overwriting existing link."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by `var`.

        Args:
            var (float or array-like): Independent variable (e.g., time or age).

        Returns:
            ndarray: Evaluated pattern values.
        """
        self._pars = sc.copy(self.pars['pars'])  # Updated to use sc.copy
        self._pars['var'] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate data for plotting the pattern.

        Args:
            vmin (float, optional): Minimum value of independent variable.
            vmax (float, optional): Maximum value of independent variable.
            step (float, optional): Step size for independent variable.

        Returns:
            tuple: Flattened independent variable and evaluated pattern values.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """Plot the pattern."""
        pl.figure(**sc.mergedicts(fig_kw or {}))
        x, y = self.generate_data(**(data_kw or {}))
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        pl.show()
        return


class StateVariable(np.ndarray):
    """
    Represents an internal state variable of the system/module.

    Inherits from numpy.ndarray and adds metadata for module, name, and scale.
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        """Custom representation including module and name."""
        modulestr = f"{self.module}." if self.module is not None else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().replace(cls_name, "")
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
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
        """Convert the state variable to a pandas DataFrame."""
        return sc.DataFrame({self.name: self})


class StateVariables(ss.Dict):  # Updated from ss.ndict to ss.Dict
    """
    Container for StateVariable instances, enforcing module consistency.
    Inherits from starsim.Dict.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattr('_module', module)  # Updated to use setattr correctly
        return

    def append(self, arg, key=None):
        """
        Append a StateVariable to the collection.

        Args:
            arg (StateVariable or list/tuple/dict): The state variable or its components.
            key (str, optional): Key for the state variable.
        """
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(module=self._module, name=arg[0], shape=arg[1], dtype=arg[2] if len(arg) > 2 else None, scale=arg[3] if len(arg) > 3 else None)
        elif isinstance(arg, dict):
            state_variable = StateVariable(module=self._module, **arg)
        else:
            state_variable = arg
        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """Convert all state variables to a pandas DataFrame."""
        data = {var.name: var for var in self.values()}
        return sc.DataFrame(data)

    def __repr__(self, *args, **kwargs):
        """Custom representation."""
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """Plot all state variables."""
        for var in self.values():
            pl.plot(var, label=var.name)
        pl.legend()
        pl.show()
        return


## ----------------- Vignettes of Data Classes --------------------------- ####
# The following classes are kept commented out as they are not currently used.
# They can be refactored similarly if needed based on starsim v2.2.0.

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
#         represented by `var` (or x).
#
#         Args:
#             var (float or array-like): Independent variable.
#
#         Returns:
#             ndarray: Evaluated results.
#         """
#         return ne.evaluate(self.equation, global_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     A linear equation class compatible with starsim's distribution framework.
#
#     Usage:
#
#     class MyModule:
#         ...
#         self.pars = {
#             'my_parameter': ss.Linear(a=1.0, b=0.0)
#         }
#
#         def some_method(self, ti):
#             exposure = self.pars['my_parameter'](ti)
#             ...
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
