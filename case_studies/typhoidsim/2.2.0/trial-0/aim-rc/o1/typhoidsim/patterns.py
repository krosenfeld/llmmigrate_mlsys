"""
Refactored code for use with the starsim library.
Maintains the same functionality and structure as the original code.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]

DEFAULT_PLOT_GRANULARITY = 128


class Pattern:
    """
    Base class for evaluating a function of a single independent variable
    (e.g., age or time), often referred to here as "var".
    Inspired by starsim's approach to parameter handling.

    Args:
        equation (str): A simple string defining the pattern as a function of 'var'
                        (e.g. "a + var * b"); must be valid for numexpr.
        pattern_name (str): The name for this pattern class (e.g. "temporal").
        name (str): The name for this particular pattern instance
                    (e.g. "seasonal_modulation_exposure").
        sim (ss.Sim): The sim to use as input to callable parameters (if needed).
        module (ss.Module): The module to use as input to callable parameters (if needed).
        debug (bool): If True, enable debug messages.
        kwargs (dict): Additional parameters for the pattern.

    Examples:
        pattern = Pattern("a + var * b", pars={'a': 2, 'b': 0})
        res = pattern(var_array)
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
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if needed) parameters

        # Internals
        self.trace = None
        self.ready = True
        self.initialized = False

        # Validate the equation (no-op placeholder)
        self.validate_equation()

        # Optionally initialize
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show the state of this pattern."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is None:
            return None
        return self.evaluate(var)

    def disp(self):
        """Return a full display of the object's parameters."""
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
        Perform basic checks to ensure the equation is well-formed or numexpr-compatible.
        For now, placeholder that can be extended if needed.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more parameters.

        Args:
            equation (str): A new equation to set, if desired.
            args (list): Positional arguments used to update the pattern's parameters.
            kwargs (dict): Newly-supplied parameters, merged into self.pars.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        self.pars[parkeys[i]] = arg
                    else:
                        raise IndexError(
                            f"Too many positional arguments supplied; no key for arg {arg}"
                        )
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Prepare the pattern for use by linking it with a Sim or Module
        if desired, and ensuring the pattern is ready.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the sim, only overwriting if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the module, only overwriting if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation over the domain represented by ``var``.
        The argument ``var`` can be a single number or a NumPy array.

        Example usage:
            var_array = np.linspace(0, 10, 101)
            y_array = pattern.evaluate(var_array)
        """
        # Copy pars safely so we don't overwrite them
        local_pars = sc.cp(self.pars)
        # Pass var in for the equation
        local_pars["var"] = var
        result = ne.evaluate(self.equation, local_dict=local_pars)
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate (x, y) data for evaluating/plotting this pattern over a range.

        Args:
            vmin (float): Minimum value of var.
            vmax (float): Maximum value of var.
            step (float): Spacing between points. If None, auto-computed.

        Returns:
            tuple: (var_array, pattern_array).
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern using matplotlib.

        Args:
            data_kw (dict): Arguments for generate_data() (e.g., vmin, vmax, step).
            fig_kw (dict): Arguments for plt.figure().
            var_name (str): Label for the x-axis (default: "var").
        """
        fig_kw = sc.mergedicts(fig_kw)
        data_kw = sc.mergedicts(data_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, label=self.equation)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.legend()
        plt.show()


class StateVariable(np.ndarray):
    """
    An array-like structure for storing an internal state of a model
    (e.g., a variable that is part of a module's internal representation),
    analogous to a "Result" array but used for intermediate states rather
    than final outputs.

    Essentially a thin wrapper around a NumPy array with some
    additional metadata (module, name, scale).
    """

    def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
        arr = np.zeros(shape=shape, dtype=dtype).view(cls)
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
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
        """
        Ensure scalar results are unwrapped while array results remain wrapped.
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert to a DataFrame for convenience.

        Returns:
            pd.DataFrame: A DataFrame with one column named self.name
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A dictionary-like structure for storing multiple StateVariable objects
    keyed by name, with references to a parent module.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable to the container. Accepts either
        a dictionary of initialization arguments or an existing StateVariable.
        """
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
        Combine all StateVariable objects into a single DataFrame.

        Returns:
            pd.DataFrame: A DataFrame of all state variables, each as a column.
        """
        columns = {}
        for name, var in self.items():
            if isinstance(var, StateVariable):
                columns[name] = np.array(var)
        if len(columns):
            return sc.dataframe(columns)
        else:
            return None

    def plot(self):
        """
        Plot each StateVariable in separate subplots or a single plot.
        (Placeholder for future implementation if needed.)
        """
        pass


# -------------------------------------------------------------------------
# The following code is retained as a reference/example of how specialized
# equation-like classes could be built on top of the above classes.
# -------------------------------------------------------------------------
#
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
#         doc="""Should be a list of the parameters and their meaning, any
#                 default or constraints might be included here as well.""",
#     )
#
#     def evaluate(self, var):
#         """
#         Generate a discrete representation of the equation for the domain
#         represented by ``var``.
#         """
#         return ne.evaluate(self.equation, global_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     Simple linear equation: result = a*var + b
#     """
#
#     equation = Field(
#         label="Linear Equation",
#         default="a * var + b",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters of a linear function",
#         default=lambda: {"a": 1.0, "b": 0.0},
#     )
#
#     # Additional specialized logic could go here...
#
# -------------------------------------------------------------------------
