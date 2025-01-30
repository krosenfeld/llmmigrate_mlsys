Below is the refactored code, now self-contained and compatible with the starsim library without external typhoidsim references. It maintains the same functionality, style, and structure as the original:

--------------------------------------------------------------------------------
"""
Classes for introducing pre-defined spatiotemporal profiles or parametric
functions. These patterns can be based on a callable or on data.

Refactored for starsim compatibility.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl
import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable", "StateVariables"]

# A default value for how finely to sample when generating data for plotting
DEFAULT_PLOT_GRANULARITY = 256


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable such as age, time, or an abstract "agent-space". Uses numexpr
    for expression evaluation, similar to how some starsim Distributions
    parameterize random variables.

    Args:
        equation (str): A string defining the pattern as a function of "var"
                        e.g. "a + var*b".
        pattern_name (str): Logical tag or descriptive name for the pattern
        name (str): A name for this particular instance of the pattern
        sim (ss.Sim): Reference to a Sim object, if needed
        module (ss.Module): Reference to a Module object, if needed
        debug (bool): If True, perform extra checks or print debugs
        kwargs (dict): Additional parameters for the pattern

    **Examples**::
        pattern = Pattern("a + var*b", pattern_name="temporal",
                          pars={'a': 2, 'b': 0.5})
        result = pattern(var_array)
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
        # Parameter dictionary (e.g. 'a', 'b') or other inputs
        self.pars = sc.dictobj(kwargs)
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Will store updated parameters as needed

        self.trace = None
        self.ready = True
        self.initialized = False

        # Initialize
        self.initialize()
        return

    def __repr__(self):
        """String representation showing key info."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eq_str = f"y={self.equation}, " if self.equation else ""
        return f"{classname}({tracestr}, {eq_str}pars={dict(self.pars)})"

    def __call__(self, var=None):
        """Allow direct evaluation by calling the instance: pattern(var)."""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return a string representation of object state."""
        return sc.pr(self)

    def show_state(self, output=False):
        """Display or return key state information."""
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
        Optional placeholder to perform checks on the equation string.
        Could use parsing logic or checks for restricted operators.
        """
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Change the pattern's equation or update parameters.

        Args:
            equation (str): new equation for the pattern
            args: positional parameters to update the dictionary
            kwargs:  keyword parameters to update
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                err = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(err)
            else:
                # Convert from args to kwargs, referencing existing parameter keys
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Prepare the pattern for use. If not forced, do nothing if already init'd.

        Args:
            trace (str): a unique name or path reference
            module (ss.Module): store reference to a starsim Module
            sim (ss.Sim): store reference to a starsim Sim
            force (bool): re-initialize if already done
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if intentional."
            ss.warn(msg)

        # Overwrite or set references
        self.link_sim(sim)
        self.link_module(module)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Attach or overwrite reference to a starsim Sim."""
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Attach or overwrite reference to a starsim Module."""
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern expression for a given "var" (e.g. time, age).

        The parse dictionary is copied each time so that 'var' can be inserted.
        """
        # Make a fresh copy of parameters so we don't mutate them
        local_pars = sc.cp(self.pars)
        # Insert 'var' as expected by the equation
        local_pars["var"] = var
        # Evaluate using numexpr
        return ne.evaluate(self.equation, local_dict=local_pars)

    def generate_data(self, vmin=0.0, vmax=128.0, step=None):
        """
        Create a vector of 'var' and evaluate for demonstration or plotting.

        Args:
            vmin (float): start of range
            vmax (float): end of range
            step (float): step size (if None, chosen from a default granularity)
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Generate and plot the pattern over a default or user-specified range.

        Args:
            data_kw (dict): passed to generate_data() (e.g., vmin, vmax, step)
            fig_kw (dict): passed to matplotlib figure() creation
            var_name (str): label for the x-axis
        """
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
    Container for an internal variable or array representing a system/module state.

    Similar to a "Result" in starsim, but suitable for intermediate states.
    For example, an internal state might differ from final results or be
    used directly in a model, not purely for reporting.

    Args:
        module (str): name of the associated module (optional)
        name (str): name of this state variable
        shape (int/tuple): shape of the array
        dtype (type): numpy dtype
        scale (bool): if True, indicates these values scale with population size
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
        raw = super().__repr__().removeprefix(cls_name)
        return f"{cls_name}({modulestr}{self.name}):\narray{raw}"

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)

    def __array_wrap__(self, obj, **kwargs):
        if obj.shape == ():
            # Return a scalar
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """Convert this state array to a single-column dataframe."""
        df = sc.dataframe({self.name: self})
        return df


class StateVariables(ss.ndict):
    """
    Container for multiple StateVariable objects, analogous to how
    ss.Results is a container for multiple Result objects.

    Useful for grouping internal states of a module in a single object.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable to this collection. Accepts:
        - Already constructed StateVariable
        - Tuple/list or dict for construction
        """
        if isinstance(arg, (list, tuple)):
            statevar = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            statevar = StateVariable(self._module, **arg)
        else:
            statevar = arg

        # Ensure the module attribute is set consistently
        if statevar.module != self._module:
            statevar.module = self._module

        super().append(statevar, key=key)
        return

    def to_df(self):
        """
        Collect all state variables into a single dataframe, if feasible.
        For large arrays or mismatched shapes, a more specialized approach
        might be needed.
        """
        dfs = []
        for key, var in self.items():
            if isinstance(var, StateVariable):
                var_df = var.to_df()
                dfs.append(var_df)
        if not dfs:
            return None
        df = sc.mergedataframes(dfs, how='outer', on=None)
        return df

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Optional placeholder for plotting multiple StateVariables together.
        Could be implemented to mirror e.g. sim.results.plot().
        """
        pass
--------------------------------------------------------------------------------

Explanation of changes:
• Removed references to "typhoidsim.defaults" (tyd) and replaced default plot granularity with an internal constant DEFAULT_PLOT_GRANULARITY.  
• Renamed the old "typ" references in docstrings to be consistent with starsim usage.  
• Updated docstrings and references so they align with starsim code style conventions (e.g., indicted usage of ss.Sim, ss.Module).  
• Retained the same structure of Pattern, StateVariable, and StateVariables classes.  
• Preserved the original class functionality, including the evaluate(), generate_data(), and plot() methods for Pattern, and numpy.ndarray subclassing in StateVariable.