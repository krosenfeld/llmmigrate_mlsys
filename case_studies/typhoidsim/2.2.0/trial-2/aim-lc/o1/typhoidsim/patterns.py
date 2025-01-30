"""
Classes that support defining simple "equation-based" patterns in Starsim.

The "Pattern" class here evaluates a user-specified equation (via numexpr)
as a function of an independent variable, e.g., time or age.

Likewise, the "StateVariable" and "StateVariables" classes provide a thin
wrapper around Starsim's array structures (BaseArr/ndict, respectively) to
record model internal states in a way analogous to how "Results" structures
record final output.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]


##############################################################################
# Defaults
##############################################################################

DEFAULT_PLOT_GRANULARITY = 128  # Replaces references to tyd.default_plot_granularity


##############################################################################
# Pattern class
##############################################################################


class Pattern(ss.Base):
    """
    A class for evaluating an equation-based pattern as a function of an
    independent variable (e.g., time, age, or something else).

    Uses numexpr to interpret the equation, e.g.:
        Pattern(equation="a + var*b", pars={'a':2, 'b':0})

    The argument 'var' is reserved for the independent variable in the equation.

    Args:
        equation (str): required; a string defining the pattern as a function of "var"
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually set during initialization; references the parent sim
        module (Module): optionally set the parent module
        debug (bool): whether to enable debug printing
        kwargs (dict): parameters for this pattern; typically including 'pars',
            which is a dict from variable names to numerical values
    """

    def __init__(self, equation, pattern_name=None, name=None, sim=None, module=None, debug=False, **kwargs):
        super().__init__()
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.dictobj(kwargs)  # e.g. might contain {"pars": {"a":2, "b":0}}
        self.sim = sim
        self.module = module
        self.debug = debug

        # Internal
        self.trace = None   # The path of this object within the parent, if any
        self.ready = True
        self.initialized = False
        self._pars = None   # Will store the evaluated parameters
        self.initialize()

    def __repr__(self):
        classname = self.__class__.__name__
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        eqstr = f"y={self.equation}, "
        pttrnstr = f"{eqstr}pars={dict(self.pars)}"
        return f"{classname}({tracestr}, {pttrnstr})"

    def __call__(self, var=None):
        """
        Alias to self.evaluate(var). If var is None, returns None.
        """
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a text representation of the object (via sc.pr())"""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the state of the object, including parameters and equation.
        """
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
        Placeholder for checking that the equation is valid.

        (Optional) In principle one could parse self.equation using e.g.
        pyparsing or another library to do more thorough checks. For now, we
        rely on numexpr's error-checking.
        """
        # Could raise an exception if invalid
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Update the equation or parameters of this Pattern.

        Usage examples:
            pattern.set(equation="a - var*b")
            pattern.set(pars={'a':1.0, 'b':2.0})
            pattern.set(5, 10) # if the pattern had 'a' and 'b' as keys
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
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
        Perform the initialization for this pattern. For now, this simply
        sets the sim/module references and marks itself as ready.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional"
            ss.warn(msg)

        # Link the sim and module, if provided
        self.link_sim(sim)
        self.link_module(module)

        self.validate_equation()

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link the pattern to a Sim object (optional)."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link the pattern to a per-Module object (optional)."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation for the provided 'var' (independent variable).

        Typically, self.pars should have a 'pars' key which is a dict of
        variables. We then combine those with var into a local dict for
        numexpr to evaluate: e.g. numexpr.evaluate("a+var*b", local_dict=...).
        """
        # Usually, the user-supplied arguments are in self.pars['pars'] = {...}, e.g. {'a':2, 'b':0}
        eq_vars = self.pars.get("pars", {})
        eq_vars = sc.dcp(eq_vars)  # Make a shallow copy
        eq_vars["var"] = var

        # Evaluate using numexpr
        return ne.evaluate(self.equation, local_dict=eq_vars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate a (var, y) pair for convenient plotting.

        By default, uses [vmin, vmax] as the domain of 'var'. If step is None,
        compute it from the domain length and DEFAULT_PLOT_GRANULARITY.
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # Evaluate in a row vector

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Simple utility for plotting the pattern for a specified domain.

        data_kw can include 'vmin', 'vmax', 'step', etc.
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        plt.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        plt.plot(x, y, lw=2, alpha=0.8)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return


##############################################################################
# StateVariable classes
##############################################################################


class StateVariable(ss.BaseArr):
    """
    A class for storing internal state in a Starsim-friendly array structure.

    Similar to ss.Result, but for internal states that might or might not be
    displayed to the user, or used for transformations later. For example,
    a "disease_stage" might be stored here.

    By default, we store the data in self.values. The constructor allows
    specifying a shape, dtype, etc., then we create a zero-filled array.
    """

    def __init__(self, module=None, name=None, shape=None, dtype=float, scale=None):
        super().__init__(values=None)
        # Actually create the zero array
        if shape is not None:
            self.values = np.zeros(shape=shape, dtype=dtype)
        else:
            self.values = np.array([], dtype=dtype)

        self.module = module
        self.name = name
        self.scale = scale
        return

    def __repr__(self):
        cls_name = self.__class__.__name__
        modlabel = f"{self.module}." if self.module else ""
        arr_str = super().__repr__().removeprefix(cls_name)
        return f"{cls_name}({modlabel}{self.name}):\narray{arr_str}"

    def to_df(self):
        """
        Convert to a one-column dataframe (with the index being array indices).
        """
        df = sc.dataframe({self.name: self.values})
        return df


class StateVariables(ss.ndict):
    """
    A container (ndict) for multiple named StateVariable objects.

    Analogous to ss.Results, but used for internal states rather than final results.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        # Store the module name or label
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Append a new StateVariable (or something convertible to one) to the container.
        """
        if isinstance(arg, (list, tuple)):
            # e.g. (name, shape) etc.
            state_var = StateVariable(module=self._module, *arg)
        elif isinstance(arg, dict):
            state_var = StateVariable(module=self._module, **arg)
        else:
            state_var = arg
            if state_var.module != self._module:
                state_var.module = self._module

        super().append(state_var, key=key)
        return

    def to_df(self):
        """
        Convert all StateVariables into a single dataframe (if consistent lengths).
        """
        # A simple approach: ensure all arrays have the same length, then combine
        # If lengths differ, raise an exception or skip them
        items = {}
        lengths = []
        for k, sv in self.items():
            length = len(sv.values)
            lengths.append(length)
            items[k] = sv.values

        unique_lengths = set(lengths)
        if len(unique_lengths) > 1:
            # Could handle differently, e.g. skip or raise an error
            raise ValueError(f"Variables have different lengths: {unique_lengths}")

        df = sc.dataframe(items)
        return df

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Optionally, can add a plotting utility here, e.g., subplots for each
        state variable. Currently not implemented.
        """
        pass