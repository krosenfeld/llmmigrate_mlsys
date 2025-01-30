"""
Classes that support introducing "pre-defined" spatiotemporal profiles as parameters.
These profiles can be based on a callable or on data. Compatible with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss


__all__ = ["Pattern", "StateVariable", "StateVariables"]


DEFAULT_PLOT_GRANULARITY = 50


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable (like age or time), or "agent-space." It uses numexpr to interpret
    an equation as a string. Conceptually analogous to how distributions are
    parameterized in starsim.

    Args:
        equation (str): Required; a string that defines the pattern as a function 
                        of the variable called 'var'.
        pattern_name (str): The name for this class of pattern, e.g. "temporal".
        name (str): The name for this particular pattern, e.g. "seasonal_modulation_exposure".
        sim (Sim): Usually determined on initialization; the sim to use as input if desired.
        module (Module): Usually determined on initialization; the module to link if desired.
        debug (bool): If True, print debug information.
        kwargs (dict): Parameters of the pattern, stored in self.pars.

    Example:
        >>> pattern = Pattern("a + var * b", pars={'a': 2, 'b': 0})
        >>> res = pattern(var)  # Evaluate the pattern at points "var"
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name: str = None,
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
        self.trace = None  # The path of this object within a parent, if relevant
        self.ready = True
        self.initialized = False

        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of the Pattern object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        patstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                patstr = f"y={self.equation}, "
        return f"{classname}({tracestr}, {patstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to .evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a full display of the object (parameters, etc.)."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object, including main attributes and parameters."""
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
        Perform basic checks that the equation is well-formed, if needed.
        This method can be extended if additional checks are required.
        """
        # Placeholder: can parse or confirm equation logic here if desired.
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation or parameters of this pattern.

        Args:
            equation (str): If provided, update the internal equation string.
            *args (list): Values for updating self.pars if used in positional form.
            **kwargs (dict): Directly update self.pars by these name/value pairs.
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
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Perform final initialization steps if needed.

        Args:
            trace (str): An optional path or name to set for debugging.
            module (Module): Link a module if needed.
            sim (Sim): Link a Sim object if needed.
            force (bool): If True, re-initialize even if already done.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if needed."
            ss.warn(msg)

        # Handle the sim, module, trace
        if trace is not None:
            self.trace = trace
        self.link_sim(sim)
        self.link_module(module)
        self.validate_equation()

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Shortcut for linking the module, only overwriting if overwrite=True."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation for the domain represented by ``var``.

        The argument var can be time, age, or anything else. It can be
        a single number or a NumPy array.

        Returns:
            The evaluated pattern as a float or NumPy array, matching the shape of var.
        """
        # Create a local copy of parameters to pass to numexpr
        if "pars" in self.pars:
            self._pars = sc.cp(self.pars["pars"])
        else:
            # If user didn't nest them under "pars", just use a shallow copy
            self._pars = sc.cp(self.pars)

        # Overwrite with "var"
        self._pars["var"] = var

        # Evaluate the equation string
        result = ne.evaluate(self.equation, local_dict=self._pars)
        return result

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Helper to create a range of values for var and evaluate the pattern.

        Args:
            vmin (float): Start of the variable range (default 0).
            vmax (float): End of the variable range (default 128).
            step (float): Step size between var. If None, automatically computed 
                          based on DEFAULT_PLOT_GRANULARITY.

        Returns:
            (x, y): 1D arrays of var values (x) and corresponding pattern values (y).
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern over a specified range of var.

        Args:
            data_kw (dict): passed to generate_data()
            fig_kw (dict): passed to plt.figure()
            var_name (str): Label for the x-axis.

        Example:
            >>> pattern = Pattern("2 + 0.5*var")
            >>> pattern.plot()
        """
        fig_kw = sc.mergedicts(fig_kw)
        data_kw = sc.mergedicts(data_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y)

        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(self.equation if self.equation else "equation")
        return


class StateVariable(np.ndarray):
    """
    A simple subclass of np.ndarray to represent an internal model state variable.

    This is very similar to a starsim Result array, but is named differently to avoid
    confusion if used for an underlying internal state. Some model states might map
    one-to-one to a stored result, while others might not.

    Args:
        module (str): Name of the parent module, e.g. "mydisease".
        name (str): Name of this state variable, e.g. "my_state".
        shape (int/tuple): Shape of the array to create.
        dtype (type): Numpy data type (e.g. float, int).
        scale (bool): Whether to regard this state as being population scaled,
                      i.e. multiplied by a factor representing total population size.

    Example::
        >>> my_state = StateVariable(module="disease", name="infected", shape=(100,))
        >>> my_state[0:5] = 10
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
        If the result of a numpy ufunc is a scalar, return it unwrapped;
        otherwise, keep it in this subclass.
        """
        if obj.shape == ():
            return obj[()]  # Convert 0-d array to a scalar
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Convert this state variable to a one-column Pandas dataframe."""
        df = sc.dataframe({self.name: self})
        return df


class StateVariables(ss.ndict):
    """
    A container for storing multiple StateVariable objects belonging to a module.

    In effect, this is a specialized dictionary-like object that requires
    all elements to be StateVariable instances, and which can link them all
    to the same module name if desired.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable to this container.

        Args:
            arg (StateVariable/dict/tuple/list): A StateVariable or parameters 
                                                 to create one.
            key (str): If provided, the dictionary key to use.
        """
        if isinstance(arg, (list, tuple)):
            # Create a StateVariable from a list or tuple
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            # Create a StateVariable from a dict
            state_variable = StateVariable(self._module, **arg)
        else:
            # Assume it's already a StateVariable
            state_variable = arg

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert all attached StateVariables to a single dataframe (if possible).

        The default implementation is left as a placeholder; you might want
        to implement logic that handles different shapes or merges them 
        column-wise, etc.
        """
        # Example placeholder for merging them into a single dataframe:
        # frames = []
        # for k, v in self.items():
        #     df = v.to_df()
        #     df.reset_index(inplace=True)  # if you want an index-based merge
        #     frames.append(df)
        # out = sc.dataframe.merge(*frames, how='outer')  # or similar logic
        pass

    def plot(self):
        """
        Placeholder method for plotting all StateVariables in this container.
        Could implement a multi-axis arrangement, etc.
        """
        pass


# -------------------- OPTIONAL: Additional Example Classes -------------------- #
# The following are commented out for reference. They show how one might
# create further specialized pattern or equation classes. Adjust as needed.
#
# class Equation(DataClass):
#     equation = Field(
#         field_type=str,
#         label="Equation as a string",
#         doc="An equation in a format that can be interpreted by numexpr",
#     )
#     pars = Field(
#         field_type=dict,
#         label="Parameters for this equation",
#         default=lambda: {},
#         doc="List of parameters and defaults, possibly with validation",
#     )
#
#     def evaluate(self, var):
#         return ne.evaluate(self.equation, global_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     A linear equation: result = a * var + b
#     """
#     equation = Field(
#         label="Linear Equation", 
#         default="a * var + b",
#     )
#     pars = Field(
#         field_type=dict, 
#         label="Parameters of a linear function", 
#         default=lambda: {"a": 1.0, "b": 0.0},
#     )
#
#     def evaluate(self, var):
#         return super().evaluate(var)
#
# End of example code.