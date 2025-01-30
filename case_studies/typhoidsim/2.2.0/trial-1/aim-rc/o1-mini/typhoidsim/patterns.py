
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Distribution):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Inherits from starsim's
    Distribution class and can be expanded in functionality.

    Args:
        equation (str): Required; a simple string that defines the pattern
            as a function of 'var'. For example, "a + var * b".
        pattern_name (str, optional): The name for this class of pattern
            (e.g., "temporal"). Defaults to None.
        name (str, optional): The name for this particular pattern
            (e.g., "seasonal_modulation_exposure"). Defaults to None.
        sim (Sim, optional): The simulation object. Usually determined
            on initialization. Defaults to None.
        module (Module, optional): The module to which this pattern is
            attached. Usually determined on initialization. Defaults to None.
        debug (bool, optional): If True, enables debug mode for verbose output.
            Defaults to False.
        **kwargs: Additional parameters of the pattern.

    **Examples**::

        # Create a simple pattern where y = 2 + var * 0
        pattern = ss.Pattern("a + var * b", pars={'a': 2, 'b': 0})
        res = pattern(var=np.linspace(0, 10, 100))

        # Plot the pattern
        pattern.plot(var_name='Time')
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
        # Initialize the parent Distribution class without a specific distribution
        super().__init__(distname='pattern', **kwargs)
        
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters
        
        # History and state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = f"y='{self.equation}', " if self.equation else ""
        string = f"ss.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is None:
            raise ValueError("Variable 'var' must be provided to evaluate the pattern.")
        return self.evaluate(var)

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output=False):
        """Show the state of the object"""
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
        Perform basic validation to ensure the equation is well-formed.
        Ensures that only allowed variables are present.
        """
        allowed_vars = {'var'}
        tokens = set(ne.necompiler.compile_expression(self.equation).sources)
        # Allow parameters defined in pars
        tokens = tokens - {'var'}
        if not tokens.issubset(self.pars.keys()):
            undefined = tokens - set(self.pars.keys())
            raise ValueError(f"Equation contains undefined variables: {undefined}")
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its
        parameters.

        Args:
            *args: Positional arguments corresponding to parameters.
            equation (str, optional): The new equation string. Defaults to None.
            **kwargs: Keyword arguments for parameters.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                raise ValueError(f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})")
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i >= len(parkeys):
                        raise IndexError(f"Too many positional arguments provided for parameters: expected {len(parkeys)}, got {len(args)}")
                    kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace: str = None, module: ss.Module = None, sim: ss.Sim = None, force: bool = False):
        """
        Initialize the pattern by linking it to the simulation and module,
        and validating the equation.

        Args:
            trace (str, optional): The trace path within the simulation for debugging.
                Defaults to None.
            module (Module, optional): The module to which this pattern is attached.
                Defaults to None.
            sim (Sim, optional): The simulation object. Defaults to None.
            force (bool, optional): If True, force re-initialization. Defaults to False.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        # Link to sim and module
        self.link_sim(sim)
        self.link_module(module)

        # Validate the equation
        self.validate_equation()

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """
        Link the pattern to the simulation.

        Args:
            sim (Sim, optional): The simulation object. Defaults to None.
            overwrite (bool, optional): If True, overwrite existing sim linkage.
                Defaults to False.
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """
        Link the pattern to a specific module.

        Args:
            module (Module, optional): The module object. Defaults to None.
            overwrite (bool, optional): If True, overwrite existing module linkage.
                Defaults to False.
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Evaluate the pattern equation at the given 'var' (e.g., time or age).

        Args:
            var (float or np.ndarray): The independent variable.

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        self._pars = sc.cp(self.pars)
        self._pars['var'] = var
        y = ne.evaluate(self.equation, local_dict=self._pars)
        return y

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None, var: np.ndarray = None):
        """
        Generate data for plotting the pattern.

        Args:
            vmin (float, optional): The minimum value of 'var'. Defaults to 0.
            vmax (float, optional): The maximum value of 'var'. Defaults to 128.
            step (float, optional): The step size for 'var'. If None, it is calculated based on
                a default plot granularity. Defaults to None.
            var (np.ndarray, optional): An array of 'var' values. If provided, overrides vmin, vmax, and step.
                Defaults to None.

        Returns:
            tuple: A tuple containing (var, y) where 'var' is the array of independent variable values,
                   and 'y' is the evaluated pattern.
        """
        if var is None:
            if step is None:
                step = float(vmax - vmin) / 128  # Default plot granularity
            var = np.arange(vmin, vmax + step, step)
        y = self.evaluate(var)
        return var, y

    def plot(self, data_kw: dict = None, fig_kw: dict = None, var_name: str = None):
        """
        Plot the pattern.

        Args:
            data_kw (dict, optional): Keyword arguments for data generation.
                Passed to generate_data(). Defaults to None.
            fig_kw (dict, optional): Keyword arguments for the figure.
                Passed to plt.subplots(). Defaults to None.
            var_name (str, optional): Label for the x-axis. Defaults to "var".

        Returns:
            matplotlib.figure.Figure: The generated figure.
        """
        fig_kw = sc.mergedicts({}, fig_kw)
        fig, ax = plt.subplots(**fig_kw)
        var, y = self.generate_data(**sc.mergedicts(data_kw))
        ax.plot(var, y, label=self.name or self.pattern_name or "Pattern")
        ax.set_title(str(self))
        ax.set_xlabel(var_name or "var")
        ax.set_ylabel(f"y = {self.equation}")
        sc.commaticks(ax)
        if not sc.isnumber(var[0]):
            sc.dateformatter(ax)
        if self.debug:
            print(f"Plotted Pattern '{self.name}' with equation: {self.equation}")
        plt.legend()
        plt.show()
        return fig


class StateVariable(ss.Arr):
    """
    This class extends ss.Arr to hold internal state variables.

    It is analogous to results arrays but used for internal module states,
    ensuring compatibility with starsim.

    Args:
        name (str): The name of this state variable.
        module (Module, optional): The parent module. Defaults to None.
        shape (int or tuple, optional): The shape of the array. Defaults to None.
        dtype (type, optional): The data type of the array. Defaults to np.float64.
        scale (bool, optional): Whether this variable scales with population size.
            Defaults to False.

    **Examples**::

        # Create a state variable named 'internal_state' for a module
        state_var = ss.StateVariable(name='internal_state', module=my_module, shape=(100,), dtype=np.float64)

        # Initialize with specific values
        state_var.values = np.random.rand(100)

        # Access as an array
        current_values = state_var.values
    """

    def __init__(
        self,
        name: str = None,
        module: ss.Module = None,
        shape: tuple = None,
        dtype: type = np.float64,
        scale: bool = False,
    ):
        # Initialize using the parent ss.Arr class
        initial_values = np.zeros(shape=shape, dtype=dtype) if shape is not None else np.array([], dtype=dtype)
        super().__init__(values=initial_values, name=name, dtype=dtype, label=name, people=None)
        
        self.module = module
        self.scale = scale
        return

    def __repr__(self):
        """Custom display to show state of object"""
        modulestr = f"{self.module}." if self.module else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}): {arrstr}"
        return out

    def to_df(self):
        """Convert the state variable to a pandas DataFrame."""
        return sc.dataframe({self.name: self.values})

    def disp(self):
        """Display the state variable."""
        return sc.pr(self)
