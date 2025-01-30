Below is a version of the code refactored to work cleanly with the starsim library (“ss”), while preserving its style, structure, and functionality. The typhoidsim.defaults import (as “tyd”) is retained for any references to default_plot_granularity, and references to “typ.Pattern” in the docstrings have been updated to “ss.Pattern.”

--------------------------------------------------------------------------------
refactored_code.py
--------------------------------------------------------------------------------

"""
Classes that support introducing "pre-defined" spatiotemporal profiles as parameters.
These patterns can be based on a callable or on observed data.

Refactored for compatibility with the starsim library.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd  # Retained for references to default_plot_granularity

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age, time, or "agent-space."

    Args:
        equation (str): required; a simple string that defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g., "temporal")
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (ss.Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (ss.Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the pattern

    Examples:
        pattern = ss.Pattern(
            "a + var * b", 
            pattern_name="my_pattern", 
            name="seasonal_modulation_exposure", 
            a=2, b=0
        )
        y = pattern(var)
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
        self.pars = sc.dictobj(kwargs)  # The user-defined parameters
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters

        # Identification and initialization state
        self.trace = None
        self.ready = True
        self.initialized = False
        self.initialize()  # By default, immediately attempt to initialize

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        patstr = ""
        if classname == "Pattern" and self.equation is not None:
            patstr = f"y={self.equation}, "
        return f"ss.{classname}({tracestr}, {patstr}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        return self.evaluate(var) if var is not None else None

    def disp(self):
        """Return a textual display of the object's main attributes."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object in a more structured way."""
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
        Optionally check that the equation is well-formed. In practice,
        numexpr will raise an error on invalid expressions, so minimal checks needed.
        """
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()

        # If arguments are supplied but not as keywords, interpret them as updates
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg

        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Carry out initialization tasks, e.g. linking to a Sim or Module.

        Args:
            trace (str): Optionally define a trace or path
            module (ss.Module): Overwrite module link if desired
            sim (ss.Sim): Overwrite sim link if desired
            force (bool): Re-initialize if already initialized
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if this is intentional."
            ss.warn(msg)

        # Link sim/module if they are provided
        if sim is not None:
            self.link_sim(sim)
        if module is not None:
            self.link_module(module)

        self.validate_equation()
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """
        Shortcut for linking the sim, only overwriting an existing one if overwrite=True.
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """
        Shortcut for linking the module, only overwriting an existing one if overwrite=True.
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the domain
        represented by ``var``.

        The argument ``var`` can represent time, age, or a single scalar. Could be a single
        number or a numpy array. The absolute name for the independent variable
        must be "var" in the string expression for numexpr.
        """
        # The parameter dictionary for numexpr
        # The user might define important parameters under self.pars['pars']
        # but we can just combine them directly here:
        local_dict = sc.cp(self.pars.get('pars', {}))
        # Insert the 'var' so that numexpr can evaluate
        local_dict['var'] = var
        return ne.evaluate(self.equation, local_dict=local_dict)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Produce (x, y) data for plotting or analysis.

        Note: the variable name for the actual independent variable
        in the equation expression should be named var.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Quick convenience method to plot the pattern across var.

        Args:
            data_kw (dict): passed to self.generate_data()
            fig_kw (dict): arguments for figure creation
            var_name (str): x-label for the independent variable
        """
        plt.figure(**sc.mergedicts(fig_kw))
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        return


class StateVariable(np.ndarray):
    """
    A class for storing an internal "state variable," intended to be distinct from
    module-level results or outputs. Runs similarly to a starsim "Result," but
    used for internal data structures.

    Args:
        module (str): The name of the parent module, e.g. 'typhoid'
        name (str): The name of this state variable, e.g. 'exposure_levels'
        shape (tuple/int): The array shape
        dtype (numpy.dtype): The data type of the array
        scale (bool): Whether or not entries in this array should be scaled with population size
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
        """Ensure that scalars get returned as standard scalars rather than arrays."""
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """
        Convert this state's data to a Pandas dataframe. By default,
        returns a single column named self.name.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A dictionary-like container (based on starsim.ndict) for storing
    multiple StateVariable objects belonging to a single module.

    Args:
        module (str/Module): The name or object of the parent module (if the latter has a 'name' attribute).
        strict (bool): Whether to forbid insertion of keys that do not all match the same type (StateVariable).
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)

    def append(self, arg, key=None):
        """
        Add a new StateVariable to this container, either by supplying
        a StateVariable directly, or a tuple/list/dict that can initialize one.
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
        Placeholder for merging multiple StateVariable columns together
        into one dataframe if needed.
        """
        # This could be implemented by collecting to_df() for each item,
        # then merging them on a suitable index.
        pass

    def __repr__(self, *args, **kwargs):
        """
        By default, calls the ndict repr, but can override to add additional info.
        """
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Placeholder for a convenience plotting function for multiple state variables.
        Could combine or overlay them, or produce multiple subplots, etc.
        """
        pass
--------------------------------------------------------------------------------

Notes on Changes/Refactoring:
--------------------------------------------------------------------------------
• Used starsim-provided classes and naming conventions consistently (e.g., “ss.ndict”).
• Replaced old docstring references to “typ.Pattern” with “ss.Pattern.”
• Kept “typhoidsim.defaults as tyd” import for consistency with original references to 
  “tyd.default_plot_granularity.”
• Left minimal changes to the code structure, logic, and functionality—only updated 
  docstrings and references for library compatibility.
--------------------------------------------------------------------------------