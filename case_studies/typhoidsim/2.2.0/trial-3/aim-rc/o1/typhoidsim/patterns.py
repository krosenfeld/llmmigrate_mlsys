"""
Classes that support introducing "pre-defined" spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data, using numexpr to evaluate
simple mathematical expressions involving a variable.

Note: This code is refactored for compatibility with the starsim library,
but keeps the same functionality and structure as originally provided.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as pl

import sciris as sc
import starsim as ss


__all__ = ["Pattern", "StateVariable", "StateVariables"]


# Default granularity for plotting
DEFAULT_PLOT_GRANULARITY = 128


class Pattern:
    """
    Base class for evaluating a function (pattern) as a function of an independent
    variable like age or time, or "agent-space." Conceptually inspired by the
    distribution classes in starsim, but specialized for evaluating an expression
    rather than sampling random variates.

    Args:
        equation (str): required; a string that defines the pattern as a function of 'var'
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): the simulation object (set automatically if part of a module, else can be set manually)
        module (ss.Module): the module that this pattern is linked with, if any
        debug (bool): whether to enable debug statements
        **kwargs (dict): additional parameters for the pattern. If you want variables
            in your expression to be settable, place them in "pars" -- see
            pattern.pars = sc.objdict({'a': 2, 'b': 4}) for example

    **Examples**::

        pattern = Pattern(
            "a + var * b",
            pattern_name="time_pattern",
            name="seasonal_modulation_exposure",
            pars={'pars': {'a': 2, 'b': 0}}
        )

        tvals = np.linspace(0, 50, 101)
        mod = pattern(tvals) # Evaluate the pattern at these timepoints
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

        # Store parameters -- note that we tuck them under 'pars' so we can easily handle them
        # if we want to pass them into the local namespace of numexpr. For instance, if we have
        # "equation='a + var * b'" we might store a=2, b=1 under self.pars['pars']:
        #   self.pars['pars'] = {'a':2, 'b':1}
        # If none are provided, we store an empty dict so we can do e.g. pattern.pars['pars']['c']=3
        # as needed.
        self.pars = sc.objdict(kwargs)  # The user-facing parameters
        if 'pars' not in self.pars:
            self.pars['pars'] = {}  # If there's no 'pars' sub-dict, create it

        self.module = module
        self.sim = sim
        self.debug = debug

        # Internal attributes
        self._pars = None  # shaped/validated and turned into the local namespace for the expression
        self.trace = None
        self.ready = True
        self.initialized = False

        # Validate the expression
        self.validate_equation()

        # Initialize
        self.initialize()
        return

    def __repr__(self):
        """ String representation """
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        eqn_str = f"y={self.equation}" if self.equation else ""
        parsdict = dict(self.pars)
        return f"{classname}({tracestr}, {eqn_str}, pars={parsdict})"

    def __call__(self, var=None):
        """ Evaluate the pattern at the supplied values of ``var`` """
        if var is not None:
            return self.evaluate(var)
        else:
            return None

    def disp(self):
        """ Return full display of the object """
        return sc.pr(self)

    def show_state(self, output=False):
        """ Show state of the object """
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
        Perform optional checks that the equation is well-formed.
        As of now, no thorough checks are done; we rely on numexpr to validate.
        """
        return

    def set(self, *args, equation=None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            equation (str): new equation to set
            args (list): if provided, interpret them as updates for the existing parameters (pars)
            kwargs (dict): direct updates to the existing parameters (pars)
        """
        if equation is not None:
            self.equation = equation
            self.validate_equation()

        # If positional arguments, interpret them as updates to the keys in self.pars['pars']
        if args:
            if kwargs:
                errormsg = (
                    f"You can supply args or kwargs, but not both "
                    f"(args={len(args)}, kwargs={len(kwargs)})"
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars['pars'].keys())
                for i, arg in enumerate(args):
                    self.pars['pars'][parkeys[i]] = arg

        # If named arguments, interpret them as updates for self.pars["pars"]
        if kwargs:
            self.pars['pars'].update(kwargs)

        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Initialize or re-initialize the pattern.

        Args:
            trace (str): a string describing where in the code structure this pattern lives
            module (ss.Module): link to a module
            sim (ss.Sim): link to a sim
            force (bool): force re-initialization
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if you want to re-initialize"
            ss.warn(msg)

        # Link sim and module, if provided
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)

        # Mark as initialized and ready
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """ Shortcut for linking to a sim, if needed """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """ Shortcut for linking to a module, if needed """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation for the specified variable values. The variable
        name in the equation must be 'var'.

        Args:
            var (array-like): the values at which to evaluate the pattern. Could
                be time or age or anything else. Must be numeric.
        Returns:
            out (np.ndarray): the array of evaluated results
        """
        # Make a copy of the parameters so we don't modify them in place
        loc = sc.cp(self.pars['pars'])
        loc['var'] = var
        return ne.evaluate(self.equation, local_dict=loc)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate an (x, y) dataset for plotting by providing a range
        for 'var'.

        Args:
            vmin (float): minimum value for var
            vmax (float): maximum value for var
            step (float): the spacing between var values
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY
        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # Make it 2D in case we want expansions
        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern for quick visualization.

        Args:
            data_kw (dict): additional keyword arguments for generate_data()
            fig_kw (dict): passed to pyplot.figure() for figure creation
            var_name (str): optional label for the independent variable in the plot
        """
        data_kw = sc.mergedicts(data_kw)
        fig_kw = sc.mergedicts(fig_kw)

        pl.figure(**fig_kw)
        x, y = self.generate_data(**data_kw)
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        return


class StateVariable(np.ndarray):
    """
    A simple ndarray-based class that stores one internal state variable of a
    system (i.e., a module). Similar to starsim Results arrays, but does not carry
    timevec or result metadata. Instead, it's used for tracking an internal state
    variable under a name.

    This class can appear anywhere an ndaarray is expected, but keeps:
        - name: the short name for the state
        - module: the parent module name
        - scale: whether or not it scales with population size (like a count)

    Example usage:
        sv = StateVariable(shape=(10,), dtype=float, name='exposure', module='typhoid')
        sv[0] = 4.5
        print(sv)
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
        Ensures that 0D arrays are returned as scalars, but
        preserves the StateVariable type for other shapes.
        """
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        """ Convert to a dataframe """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    A simple container for storing multiple StateVariable objects, akin to how
    Results objects might store multiple results. The difference is that these
    track internal state variables rather than final results.

    Example usage:
        svs = StateVariables('some_module')
        svs['exposure'] = StateVariable(name='exposure', shape=(10,), dtype=float)
        print(svs)
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self.setattribute('_module', module)
        return

    def append(self, arg, key=None):
        """
        Add a new state variable to the dictionary. Similar to self[key] = value,
        except with slightly more logic around linking to the module.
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
        Optionally convert all state variables to a single dataframe.
        Since these represent internal states, they usually won't have a shared
        time dimension, so in that case, they're simply concatenated by column.
        """
        frames = []
        for k, sv in self.items():
            frames.append(sv.to_df())
        if len(frames):
            return sc.dataframe.hstack(frames)
        else:
            return sc.dataframe()

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """
        Placeholder for optionally plotting each state variable, if desired.
        Not implemented here.
        """
        pass
