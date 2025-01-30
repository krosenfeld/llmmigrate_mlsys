"""
Classes that introduce "pre-defined" spatiotemporal profiles as parameters.
These patterns can be based on a callable or on data.

Refactored for compatibility with the starsim library.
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
    Base class for evaluating a function of an independent variable
    (e.g., time, age, or "agent-space"). Conceptually similar to how a starsim
    Distribution might work, but here focusing on evaluating an expression
    via numexpr.

    Args:
        equation (str): required; a string defining the pattern as a function of 'var', e.g. "a + var * b"
        pattern_name (str): optional; the category of pattern (e.g. "temporal")
        name (str): optional; the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (ss.Sim): optional; used if the pattern depends on the active simulation
        module (ss.Module): optional; the module that the pattern is attached to
        debug (bool): whether to show debug messages
        kwargs (dict): parameters for the pattern; typically includes "pars", a dict of parameters used in the expression

    Examples:
        >>> pattern = Pattern("a + var*b", pattern_name="temporal", name="seasonality", pars={'a':2, 'b':3})
        >>> outvals = pattern(var=np.linspace(0, 10, 11))

    Note:
        - The expression must reference 'var' as the independent variable.
        - Use pattern.pars['pars'] as a dictionary for parameters inside the expression.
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
        self.sim = sim
        self.module = module
        self.debug = debug

        # The user-defined kwargs; typically "pars" is expected to hold the expression parameters
        self.pars = sc.dictobj(kwargs)

        self.trace = None  # The path of this object within a container
        self.ready = True
        self.initialized = False

        self.validate_equation()
        self.initialize()  # Mark as initialized
        return

    def __repr__(self):
        """Custom display to show the pattern object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """
        Shorthand syntax for evaluating the pattern, i.e. pattern(var).
        If var is None, returns None.
        """
        if var is None:
            return None
        return self.evaluate(var)

    def disp(self):
        """Return a full display of the object as a string."""
        return sc.pr(self)

    def show_state(self, output=False):
        """
        Show the state of the object for debugging or introspection.
        If output=False, prints the state; if True, returns a dict.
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
        Perform basic checks on the supplied equation string.
        Additional checks can be implemented here if needed.
        """
        # e.g., parse it with pyparsing or attempt a dry-run with numexpr
        pass

    def set(self, *args, equation=None, **kwargs):
        """
        Change the equation or one or more of its parameters.

        If positional args are used, they will map to existing self.pars keys in order.
        If equation is supplied, update the underlying equation.
        """
        if equation:
            self.equation = equation
            self.validate_equation()

        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:
                # Map each arg to an existing key in the same order
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    self.pars[parkeys[i]] = arg

        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace=None, module=None, sim=None, force=False):
        """
        Mark the Pattern as initialized, link it to a sim or module if provided.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized; use force=True if re-initialization is intentional."
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim=None, overwrite=False):
        """Link or re-link this pattern to a particular sim, if needed."""
        if (not self.sim or overwrite) and (sim is not None):
            self.sim = sim
        return

    def link_module(self, module=None, overwrite=False):
        """Link or re-link this pattern to a particular module, if needed."""
        if (not self.module or overwrite) and (module is not None):
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the equation over the domain represented by var.
        The expression must use 'var' as the variable name.

        Args:
            var: a scalar or array-like, e.g. time or age or something else

        Returns:
            array of the same shape as var containing the evaluated expression
        """
        # Usually, the parameters for the expression are stored in self.pars['pars'] if used
        local_pars = self.pars.get("pars", {})
        # We copy them safely so as not to mutate self.pars:
        local_pars = sc.dcp(local_pars)
        local_pars["var"] = var

        # Evaluate using numexpr
        out = ne.evaluate(self.equation, local_dict=local_pars)
        return out

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate a 1D array of values from vmin to vmax, and evaluate the pattern
        on that domain. Used for convenience when plotting.

        Args:
            vmin (float): the minimum value of the domain
            vmax (float): the maximum value of the domain
            step (float): the step length; if None, chosen from typhoidsim.defaults

        Returns:
            (var_flat, y_flat): arrays suitable for plotting
        """
        if step is None:
            step = float(vmax - vmin) / float(tyd.default_plot_granularity)

        var = np.arange(vmin, vmax + step, step)
        var_2d = var[np.newaxis, :]  # Expand dims so that shape matches typical usage
        y = self.evaluate(var_2d)
        return var, y.flat

    def plot(self, data_kw=None, fig_kw=None, var_name=None):
        """
        Plot the pattern over a specified range. data_kw can include vmin, vmax, step.

        Args:
            data_kw (dict): passed to generate_data()
            fig_kw (dict): passed to matplotlib.pyplot.figure()
            var_name (str): axis label for the independent variable
        """
        dkw = sc.mergedicts(data_kw)
        fkw = sc.mergedicts(fig_kw)
        pl.figure(**fkw)
        x, y = self.generate_data(**dkw)
        pl.plot(x, y)
        pl.title(str(self))
        pl.xlabel(var_name or "var")
        pl.ylabel(f"{self.equation}")
        return


class StateVariable(ss.BaseArr):
    """
    Similar to starsim.Results, but used to store an internal state variable
    rather than a final result array. Internally, it inherits from ss.BaseArr
    to keep array-like functionality but with additional metadata.

    Args:
        module (str): the module name or identifier
        name (str): the name of this state variable, e.g. "exposure"
        shape (int or tuple): shape for the underlying array
        dtype (numpy dtype): data type
        scale (bool): whether this variable scales with population size
    """

    def __init__(self, module=None, name=None, shape=None, dtype=None, scale=None):
        # Store metadata
        self.module = module
        self.name = name
        self.scale = scale

        # Create the underlying array
        if shape is not None:
            arr = np.zeros(shape=shape, dtype=dtype)
        else:
            arr = np.array([], dtype=dtype)

        super().__init__(values=arr)

    def __repr__(self):
        modstr = f"{self.module}." if self.module else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modstr}{self.name}):\narray{arrstr}"
        return out

    def to_df(self):
        """
        Export this state variable as a pandas dataframe with a single column.

        Returns:
            pd.DataFrame
        """
        return sc.dataframe({self.name: self.values})


class StateVariables(ss.ndict):
    """
    Container for multiple StateVariable objects, keyed by name or another identifier.
    Similar to starsim.Results, but specifically for internal model state.

    Args:
        module (str or Module): the module name or object associated with these state variables
        strict (bool): whether keys in the container must be StateVariable objects
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key=None):
        """
        Add a new StateVariable (or dict or list) to the container.

        Args:
            arg (StateVariable, dict, or list): the object(s) to append
            key (str): optional key
        """
        if isinstance(arg, (list, tuple)):
            # e.g. [module, name, shape, dtype, scale] or something
            state_var = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_var = StateVariable(self._module, **arg)
        else:
            state_var = arg

        if state_var.module != self._module:
            state_var.module = self._module

        super().append(state_var, key=key)
        return

    def to_df(self):
        """
        Combine all contained StateVariables into a single DataFrame, side by side.

        Returns:
            pd.DataFrame
        """
        dfs = []
        for k, v in self.items():
            if isinstance(v, StateVariable):
                dfs.append(v.to_df())
        if len(dfs):
            df = sc.dataframe.merge(*dfs)
        else:
            df = sc.dataframe()
        return df

    def plot(self):
        """
        Placeholder method for plotting multiple StateVariables as subplots, etc.
        Implementation left to the user.
        """
        pass


# Example placeholders for other data classes or advanced usage:
# class Equation(DataClass):
#     equation = Field(...)
#     ...
#
# class Linear(Equation):
#     """
#     A linear function, e.g. result = a*var + b
#     """
#     ...
#
# etc.
