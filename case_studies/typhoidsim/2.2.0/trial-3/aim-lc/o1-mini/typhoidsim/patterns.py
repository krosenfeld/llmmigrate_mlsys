
"""
Classes that support introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.
"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt  # Updated to use plt instead of pl

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    and Arr classes, can be expanded in functionality.

    Args:
        equation (str): Required; a simple string that defines the pattern
            as a function of var (e.g., "a + var * b").
        pattern_name (str): The name for this class of pattern (e.g., "temporal").
        name (str): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim): Usually determined on initialization; the sim to use as input to callable parameters.
        module (Module): Usually determined on initialization; the module to use as input to callable parameters.
        **kwargs (dict): Parameters of the pattern.

    **Examples**::
        pattern = typ.Pattern("a + var * b", pars={'a': 2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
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
        self.pars = ss.objdict(kwargs)  # Replaced sc.dictobj with ss.objdict
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed (if necessary) parameters

        # History and random state
        self.trace = None  # The path of this object within the parent
        self.ready = True
        self.initialized = False
        self.initialize()
        return

    def __repr__(self):
        """Custom display to show state of object"""
        tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
        classname = self.__class__.__name__
        pttrnstr = ""
        if classname == "Pattern":
            if self.equation is not None:
                pttrnstr = f"y={self.equation}, "
        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
        return string

    def __call__(self, var=None):
        """Alias to self.evaluate(var)"""
        if var is not None:
            return self.evaluate(var)
        return None

    def disp(self):
        """Return full display of object"""
        return sc.pr(self)

    def show_state(self, output: bool = False):
        """Show the state of the object"""
        keys = [
            "pars",
            "equation",
            "ready",
        ]
        data = {key: getattr(self, key, None) for key in keys}
        state_str = f"{self}"
        for key, val in data.items():
            state_str += f"\n{key:9s} = {val}"
        if output:
            return data
        else:
            print(state_str)
            return

    def validate_equation(self):
        """
        Perform basic checks to ensure the equation is well-formed.
        TODO: Implement actual validation logic.
        """
        # Example: Check for the presence of 'var' in the equation
        if "var" not in self.equation:
            errormsg = f"The equation '{self.equation}' must include the independent variable 'var'."
            raise ValueError(errormsg)
        # Additional validation can be added here
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set (change) the equation of this pattern, or one or more of its parameters.

        Args:
            *args: Positional arguments corresponding to parameter values.
            equation (str): The new equation string.
            **kwargs: Keyword arguments for parameter values.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = f"You can supply args or kwargs, but not both (args={len(args)}, kwargs={len(kwargs)})"
                raise ValueError(errormsg)
            else:  # Convert from args to kwargs
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
                    else:
                        warnmsg = f'Extra args are ignored: {arg}'
                        ss.warn(warnmsg)
        if kwargs:
            self.pars.update(kwargs)
            # self.process_pars(call=False)  # Placeholder for additional processing if needed
        return

    def initialize(self, trace: str = None, module: ss.Module = None, sim: ss.Sim = None, force: bool = False):
        """
        Initialize the Pattern object by linking it to the simulation and module.

        Args:
            trace (str): The trace path within the simulation.
            module (Module): The parent module.
            sim (Sim): The simulation object.
            force (bool): Whether to force re-initialization.
        """
        if self.initialized and not force:
            msg = f"Pattern {self} is already initialized, use force=True if intentional"
            ss.warn(msg)

        # Link to sim and module
        self.link_sim(sim, overwrite=force)
        self.link_module(module, overwrite=force)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: ss.Sim = None, overwrite: bool = False):
        """
        Link the Pattern to a Sim object.

        Args:
            sim (Sim): The simulation object to link.
            overwrite (bool): Whether to overwrite an existing link.
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: ss.Module = None, overwrite: bool = False):
        """
        Link the Pattern to a Module object.

        Args:
            module (Module): The module to link.
            overwrite (bool): Whether to overwrite an existing link.
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var):
        """
        Generate a discretized representation of the equation for the given variable.

        Args:
            var (float or np.ndarray or pd.Series): The independent variable (e.g., time or age).

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        # Prepare parameters
        self._pars = sc.cp(self.pars)
        self._pars["var"] = var

        # Evaluate the equation using numexpr
        try:
            result = ne.evaluate(self.equation, local_dict=self._pars)
        except Exception as e:
            errormsg = f"Error evaluating equation '{self.equation}' with var={var}: {e}"
            ss.warn(errormsg)
            result = np.zeros_like(var)

        return result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points based on the defined pattern equation.

        Args:
            vmin (float): Minimum value of the variable.
            vmax (float): Maximum value of the variable.
            step (float): Step size between values. If None, it is calculated based on default granularity.

        Returns:
            tuple: Tuple containing flattened arrays of variable and pattern values.
        """
        if step is None:
            step = float(vmax - vmin) / tyd.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        var = var[np.newaxis, :]

        y = self.evaluate(var)
        return var.flat, y.flat

    def plot(
        self,
        data_kw: dict = None,
        fig_kw: dict = None,
        var_name: str = None,
    ):
        """
        Plot the defined pattern.

        Args:
            data_kw (dict): Keyword arguments for data generation.
            fig_kw (dict): Keyword arguments for the figure.
            var_name (str): Label for the independent variable axis.
        
        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        fig_kw = sc.mergedicts({"figsize": (8, 6)}, fig_kw)
        plt.figure(**fig_kw)
        x, y = self.generate_data(**sc.mergedicts(data_kw))
        plt.plot(x, y, label=self.name if self.name else "Pattern")
        plt.title(str(self))
        plt.xlabel(var_name or "var")
        plt.ylabel(f"{self.equation}")
        plt.legend()
        plt.tight_layout()
        return plt.gcf()


class StateVariable(ss.Arr):
    """
    This class represents an internal state variable of a module, identical to Results but more generic.
    It inherits from starsim's Arr classes to ensure compatibility with the updated starsim library.

    Args:
        module (str): The name of the parent module (e.g., 'hiv').
        name (str): The name of this state variable (e.g., 'susceptible').
        shape (int or tuple): The shape of the array.
        dtype (dtype): The data type of the array.
        scale (bool): Whether the state variable scales with population size.
    
    **Examples**::
        state_var = ss.StateVariable(module='Disease', name='infected', shape=1000, dtype=bool)
        state_var[:] = False  # Set all to False
    """

    def __new__(
        cls,
        module: str = None,
        name: str = None,
        shape: tuple = None,
        dtype: np.dtype = np.bool_,
        scale: bool = False,
    ):
        arr = ss.Arr.zeros(shape=shape, dtype=dtype).view(cls)  # Utilize starsim's Arr class
        arr.name = name
        arr.module = module
        arr.scale = scale
        return arr

    def __repr__(self):
        """Custom display to show state of object"""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = super().__repr__().removeprefix(cls_name)
        out = f"{cls_name}({modulestr}{self.name}):\n{arrstr}"
        return out

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.name = getattr(obj, "name", None)
        self.module = getattr(obj, "module", None)
        self.scale = getattr(obj, "scale", None)
        return

    def to_df(self):
        """
        Convert the state variable to a Pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame with the state variable.
        """
        return sc.dataframe({self.name: self})


class StateVariables(ss.ndict):
    """
    Container for managing multiple StateVariable instances within a module.
    Inherits from starsim's ndict to ensure compatibility with the updated starsim library.
    
    Args:
        module (str): The name of the parent module (e.g., 'hiv').
        **kwargs: Additional keyword arguments for StateVariable initialization.
    
    **Examples**::
        states = ss.StateVariables(module='Disease')
        states.append({'name': 'susceptible', 'dtype': bool, 'scale': True})
        states.append({'name': 'infected', 'dtype': bool, 'scale': True})
    """

    def __init__(self, module: str, strict: bool = True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, "name"):
            module = module.name
        self.setattribute("_module", module)
        return

    def append(self, arg, key: str = None):
        """
        Append a new StateVariable to the container.

        Args:
            arg (dict or list or tuple or StateVariable): The StateVariable to append.
            key (str): Optional key to assign to the StateVariable.
        """
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        elif isinstance(arg, StateVariable):
            state_variable = arg
        else:
            errormsg = f"Unsupported type {type(arg)} for StateVariable append."
            raise TypeError(errormsg)

        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        """
        Convert all StateVariables in the container to a Pandas DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing all state variables.
        """
        data = {k: v.to_df() for k, v in self.items() if isinstance(v, StateVariable)}
        df = sc.dataframe.from_dict(data)
        return df

    def __repr__(self, *args, **kwargs):
        """Custom representation for the container."""
        return super().__repr__(*args, **kwargs)

    def plot(self):
        """Placeholder for plotting functionality."""
        for key, state_var in self.items():
            state_var.plot()
        plt.tight_layout()
        plt.show()
        return
