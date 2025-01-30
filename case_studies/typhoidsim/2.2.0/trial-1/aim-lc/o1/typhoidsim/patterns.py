"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

Maintains consistency with the starsim library, using
a similar style to other classes like ss.BaseArr and ss.ndict.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl
import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd


__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable (like age, time, or other agent-space dimensions). Conceptually
    similar to a starsim distribution, but deterministically defined by a
    numexpr equation instead of random draws.

    Args:
        equation (str): required; a string defining the pattern as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        debug (bool): whether to display additional debugging info
        kwargs (dict): parameters of the pattern

    Example usage:
        pattern = typ.Pattern("a + var * b", pars={'a': 2, 'b': 0})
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
        # Store user-defined parameters here (including e.g., {'pars': {...}} if desired)
        self.pars = sc.dictobj(kwargs)
        self.module = module
        self.sim = sim
        self.debug = debug

        # Internal copies
        self._pars = None  # Validated or transformed parameters
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False

        # Validate the equation
        self.validate_equation()

        # Auto-initialize by default
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern" and self.equation is not None:
            pttrnstr = f"y={self.equation}, "
        return f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        else:
            return None

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the state of the object.
        """
        keys = [
            "pars",
            "equation",
            "ready",
        ]
        data = {key: getattr(self, key, None) for key in keys}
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
        Perform basic checks that the equation is well formed.
        Currently a placeholder for expansions, e.g. using:
          https://github.com/pyparsing/pyparsing/blob/master/examples/fourFn.py
        or any other approach. For now, rely on numexpr's internal checks.
        """
        # Potential expansions to parse or transform equation if needed
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern or its parameters.
        If passing args rather than kwargs, the new values are matched to
        existing self.pars in order.
        """
        if equation:
            self.equation = equation
            self.validate_equation()

        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:
                # Convert from positional args to named keys from self.pars
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[parkeys[i]] = arg

        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Set references to the sim and module if provided.
        Typically called automatically on creation of the pattern.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if re-initialization is needed."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Shortcut for linking the sim, only overwriting an existing one if overwrite=True."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Shortcut for linking the module."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern for a given "var" (which can be float or array).
        The equation is computed via numexpr, with "var" plus self.pars used
        as local variables in the expression.

        The user may store parameters in self.pars, typically under the key "pars".
        E.g. self.pars = {'pars':{'a':2, 'b':3}, 'other':99}.
        In that case, if the main expression references e.g. "a" or "b", it is expected that
        they live in self.pars['pars'].

        Example usage:
            p = Pattern("a + var*b", pars={'pars':{'a':1, 'b':2}})
            y = p.evaluate(np.linspace(0,10,50))
        """
        if "pars" in self.pars and isinstance(self.pars["pars"], dict):
            # Copy the main dictionary of parameters
            self._pars = sc.dcp(self.pars["pars"])
        else:
            # If no dict "pars" is defined, just use self.pars as is
            self._pars = sc.dcp(self.pars)

        # In either case, we must supply var for the expression
        self._pars["var"] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate discrete data for plotting or other analysis, sampling from vmin to vmax.

        The variable name in the expression is "var".
        """
        if step is None:
            step = float(vmax - vmin) / float(tyd.default_plot_granularity)

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern from vmin to vmax using the specified step.

        Args:
            data_kw (dict): passed to generate_data()
            fig_kw (dict): passed to pl.figure()
            var_name (str): label for the x-axis
        """
        pl.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(self.equation)
        return


class StateVariable(ss.BaseArr):
    """
    A container for storing internal state variables, analogous to how starsim
    uses Result or Arr. In older code, might have been a subclass of np.ndarray.
    Here, we switch to using starsim's BaseArr for more flexible behavior.

    This is meant for a single array for one variable. For collecting multiple
    state variables, see the StateVariables class below.

    Args:
        module (str): the name of the parent module
        name (str): the name of the variable
        shape (int or tuple): shape of the array
        dtype (type): numpy dtype
        scale (bool): whether or not it scales with population size
        values (array): optional array to initialize with
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=True, values=None):
        # Store metadata
        self.module = module
        self.name = name
        self.scale = scale

        # If a shape is supplied, create an array; else if values is supplied, use that
        if values is not None:
            arr = np.array(values, dtype=dtype)
        elif shape is not None:
            arr = np.zeros(shape=shape, dtype=dtype)
        else:
            # Default to empty float array if neither shape nor values are given
            arr = np.array([], dtype=dtype if dtype else float)

        # Initialize the BaseArr
        super().__init__(arr)
        return

    def __repr__(self):
        modstr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arr_str = super().__repr__()
        return f"{cls_name}({modstr}{self.name}):\n{arr_str}"

    def to_df(self):
        """
        Convert to a dataframe, returning a single column
        named after self.name.
        """
        df = sc.dataframe({self.name: self.values})
        return df


class StateVariables(ss.ndict):
    """
    A dictionary-like container to hold multiple StateVariable instances.

    Typically used by a single module that tracks multiple state arrays.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable either by passing a tuple or dict of arguments,
        or a StateVariable directly.
        """
        if isinstance(arg, (list, tuple)):
            # e.g. (name, shape, dtype, scale)
            state_variable = StateVariable(module=self._module, *arg)
        elif isinstance(arg, dict):
            # e.g. dict(name=..., shape=..., dtype=..., scale=...)
            state_variable = StateVariable(module=self._module, **arg)
        else:
            # e.g. a pre-constructed StateVariable
            state_variable = arg

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert each StateVariable to a dataframe column. Combine into one single dataframe if possible.
        """
        # Ideally we want to combine all columns. If they have different lengths, we fallback
        # to an object dict or other approach.
        # For now, just do a naive merge.
        dfs = []
        for k, v in self.items():
            dfs.append(v.to_df())
        if len(dfs):
            df = dfs[0]
            for d in dfs[1:]:
                if len(d) == len(df):
                    df = df.merge(d, left_index=True, right_index=True)
                else:
                    # Fallback: just concat with outer join
                    df = df.join(d, how="outer")
        else:
            df = None
        return df

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Basic placeholder to demonstrate how these variables
        might be plotted together (not fully implemented).
        """
        pass


# ----------------- Additional commented code about possible expansions ---------------------------

# class Equation(DataClass):
#     equation = Field(
#         field_type=str,
#         label="Equation as a string",
#         doc="""The equation in a format that can be interpreted by numexpr""",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters for this equation",
#         default=lambda: {},
#         doc="""Dictionary of the parameters and their meaning.""",
#     )
#
#     def evaluate(self, var):
#         """
#         Generate a discrete representation of the equation for the domain
#         represented by var or x.
#         """
#         return ne.evaluate(self.equation, global_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     A linear equation, e.g. "a*var + b".
#     """
#
#     equation = Field(
#         label="Linear Equation",
#         default="a * var + b",
#         doc="result = a*var + b",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters of a linear function",
#         default=lambda: {"a": 1.0, "b": 0.0},
#     )
#
#     def evaluate(self, var):
#         return ne.evaluate(self.equation, global_dict=self.pars)
