
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

Refactored to be compatible with the starsim library,
maintaining the same style, functionality, and structure.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

# Define a default plot granularity similar to typhoidsim.defaults
DEFAULT_PLOT_GRANULARITY = 1000


__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Integrated with starsim's
    parameter framework and compatible with its module system.

    Args:
        equation (str): Required; a simple string that defines the pattern
                        as a function of 'var'.
        pattern_name (str): The name for this class of pattern (e.g., "temporal").
        name (str): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim, optional): The simulation object to use as input to callable parameters.
        module (Module, optional): The module object to use as input to callable parameters.
        debug (bool, optional): Whether to run in debug mode.
        **kwargs: Additional parameters for the pattern.

    **Examples**::

        pattern = ss.Pattern("a + var * b",
                             pars={'a': 2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation: str,
        pattern_name: str = None,
        name: str = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.pars = sc.objdict(kwargs)  # User-defined parameters
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # History and state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object."""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y={self.equation}, " if self.equation else ""
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)."""
        if var is not None:
            return self.evaluate(var)
        else:
            return None

    def disp(self):
        """Return full display of the object."""
        return sc.pr(self)

    def show_state(self, output: bool = False):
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
        This can include verifying supported operators and variables.
        """
        # Example: Ensure that only allowed variables and operators are used
        allowed_vars = {'var'}
        allowed_ops = {'+', '-', '*', '/', '**', '(', ')'}
        tokens = ne.necompiler.parser.parse_tokens(self.equation)
        for token in tokens:
            if token.isalpha() and token not in allowed_vars:
                raise ValueError(f"Invalid variable '{token}' in equation.")
            elif token not in allowed_ops and not token.isalpha() and not token.replace('.', '', 1).isdigit():
                raise ValueError(f"Invalid operator or token '{token}' in equation.")
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            *args: Positional arguments corresponding to parameter values.
            equation (str, optional): New equation string to set.
            **kwargs: Keyword arguments for parameter values.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                raise ValueError(f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})")
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                if len(args) > len(parkeys):
                    raise ValueError("Too many positional arguments provided.")
                for i, arg in enumerate(args):
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace: str = None, module: ss.Module = None, sim: ss.Sim = None, force: bool = False):
        """
        Initialize the pattern by linking it to the simulation and module.

        Args:
            trace (str, optional): The trace path of this pattern within the parent.
            module (Module, optional): The module object.
            sim (Sim, optional): The simulation object.
            force (bool, optional): Whether to force re-initialization.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        self.link_sim(sim)
        self.link_module(module)
        self.validate_equation()
        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """
        Link the pattern to the simulation.

        Args:
            sim (Sim, optional): The simulation object.
            overwrite (bool, optional): Whether to overwrite an existing link.
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return self

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """
        Link the pattern to a module.

        Args:
            module (Module, optional): The module object.
            overwrite (bool, optional): Whether to overwrite an existing link.
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return self

    def evaluate(self, var: np.ndarray):
        """
        Evaluate the pattern equation over the provided variable.

        Args:
            var (np.ndarray): The independent variable array (e.g., time, age).

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        # Combine parameters with the independent variable
        current_pars = sc.cp(self.pars)
        current_pars['var'] = var
        # Evaluate the equation using numexpr for efficiency
        try:
            result = ne.evaluate(self.equation, local_dict=current_pars)
        except ne.NumExprError as e:
            raise ValueError(f"Error evaluating equation '{self.equation}': {e}")
        return result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points for the pattern over a specified range.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size between points. If None, it is
                                     calculated based on DEFAULT_PLOT_GRANULARITY.

        Returns:
            tuple: Tuple containing:
                   - np.ndarray: Flattened array of the independent variable.
                   - np.ndarray: Flattened array of the evaluated pattern.
        """
        if step is None:
            step = float(vmax - vmin) / DEFAULT_PLOT_GRANULARITY

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]  # Make it two-dimensional for numexpr compatibility

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(self, data_kw: dict = None, fig_kw: dict = None, var_name: str = None):
        """
        Plot the pattern function over a specified range.

        Args:
            data_kw (dict, optional): Additional keyword arguments for generate_data().
            fig_kw (dict, optional): Additional keyword arguments for plt.figure().
            var_name (str, optional): Label for the x-axis.
        """
        data_kw = sc.mergedicts({}, data_kw)
        fig_kw = sc.mergedicts({}, fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y)
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.grid(True)
        plt.tight_layout()
        return


class StateVariable(ss.Arr):
    """
    A generic state variable class compatible with starsim's array handling.
    Inherits from starsim's Arr class, allowing it to integrate seamlessly
    with the simulation's state management.

    Args:
        name (str): The name for the state variable.
        dtype (numpy.dtype): The data type for the array (default is float).
        default (any): The default value or distribution for initializing new agents.
        label (str): A human-readable label for the state variable.
        people (ss.People, optional): Reference to the People object for dynamic growth.

    **Examples**::

        state_var = ss.StateVariable(name='incubation_time', dtype=float, default=5.0)
    """

    def __init__(
        self,
        name: str = None,
        dtype: np.dtype = ss.dtypes.float,
        default: any = None,
        label: str = None,
        people: ss.People = None,
    ):
        super().__init__(name=name, dtype=dtype, default=default, label=label, people=people)
        return

    def __repr__(self):
        """Custom display to show state of object."""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\narray{arrstr}"
        return out

    def to_df(self):
        """
        Convert the state variable to a Pandas DataFrame.

        Returns:
            pd.DataFrame: A DataFrame with the state variable.
        """
        return sc.dataframe({self.name: self.values})

    def update(self, *args, **kwargs):
        """
        Update the state variable with new values.

        Args:
            *args: Positional arguments for updating values.
            **kwargs: Keyword arguments for updating values.
        """
        super().update(*args, **kwargs)
        return
