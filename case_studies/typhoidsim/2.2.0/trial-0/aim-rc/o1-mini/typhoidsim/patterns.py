
# FILENAME: starsim/patterns.py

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

__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern(ss.Dist):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'.
    
    This class inherits from starsim's Distribution to integrate with starsim's RNG
    and parameter framework, while providing deterministic pattern evaluation.
    
    Args:
        equation (str): Required. A simple string that defines the pattern
                        as a function of `var` (e.g., "a + var * b").
        name (str): Optional. The name for this particular pattern.
        pars (dict): Optional. Dictionary of parameters used in the equation.
                     Example: {'a': 2, 'b': 0}.
        sim (Sim): Optional. The simulation object, used for accessing global simulation parameters.
        module (Module): Optional. The module object, used for accessing module-specific parameters.
        debug (bool): Optional. Whether to enable debug messages.
        kwargs (dict): Additional keyword arguments for further customization.
    
    **Examples**::
    
        pattern = ss.Pattern("a + var * b", name="linear_trend", pars={'a': 2, 'b': 0.5})
        value = pattern(var=10)  # Evaluates to 2 + 10 * 0.5 = 7
    """

    def __init__(
        self,
        equation: str,
        name: str = None,
        pars: dict = None,
        sim: ss.Sim = None,
        module: ss.Module = None,
        debug: bool = False,
        **kwargs,
    ):
        # Initialize the base Distribution
        super().__init__(distname='pattern', dtype=ss.dtypes.float, **kwargs)
        
        # Assign attributes
        self.equation = equation
        self.name = name or "unnamed_pattern"
        self.pars = sc.dictobj(pars or {})
        self.sim = sim
        self.module = module
        self.debug = debug
        self._pars = None  # Internal parameters after processing

        # Validate the equation
        self.validate_equation()
        
        # Initialize the pattern
        self.initialize()
        return

    def validate_equation(self):
        """
        Perform basic validation to ensure the equation is well-formed.
        This can include checks for allowed operators, variables, etc.
        """
        # Basic check to ensure 'var' is in the equation
        if 'var' not in self.equation:
            errormsg = f"The equation '{self.equation}' must include the variable 'var'."
            raise ValueError(errormsg)
        
        # Additional validations can be added here
        return

    def evaluate(self, var: np.ndarray):
        """
        Evaluate the equation based on the provided variable.
        
        Args:
            var (float or np.ndarray): The independent variable (e.g., time, age).
        
        Returns:
            np.ndarray: The evaluated pattern values.
        """
        # Prepare local parameters for evaluation
        self._pars = sc.dcp(self.pars)  # Deep copy to avoid side-effects
        self._pars['var'] = var
        
        try:
            # Evaluate the equation using numexpr for efficient computation
            result = ne.evaluate(self.equation, local_dict=self._pars)
            if self.debug:
                ss.printv(f"Evaluating Pattern '{self.name}': {self.equation} with var={var} => {result}", 1, self.debug)
            return result
        except Exception as e:
            errormsg = f"Error evaluating equation '{self.equation}' with var='{var}': {e}"
            raise ValueError(errormsg) from e

    def make_rvs(self):
        """
        Override the make_rvs method to return deterministic values based on the equation.
        This ensures compatibility with starsim's distribution framework.
        
        Returns:
            np.ndarray: The deterministic pattern values.
        """
        # Ensure 'var' is provided in parameters
        if 'var' not in self.pars:
            errormsg = f"Pattern '{self.name}' requires a 'var' parameter to evaluate the equation."
            raise ValueError(errormsg)
        
        var = self.pars.pop('var')  # Extract 'var' from parameters
        y = self.evaluate(var)
        return y


class StateVariable(ss.FloatArr):
    """
    Array-like container for holding internal state variables.
    
    Inherits from starsim.FloatArr to integrate seamlessly with starsim's state management.
    
    Args:
        module (str): Name of the parent module.
        name (str): Name of the state variable.
        shape (int or tuple): Shape of the state variable array.
        dtype (data type): Data type of the array; defaults to float.
        scale (bool): Whether to apply scaling (e.g., population scaling).
    """
    
    def __init__(self, module: str = None, name: str = None, shape=None, dtype=ss.dtypes.float, scale: bool = False):
        super().__init__(name=name, dtype=dtype, default=0.0, label=name)
        self.module = module
        self.scale = scale
        if shape is not None:
            self.values = np.zeros(shape=shape, dtype=dtype)
        return

    def __repr__(self):
        """Custom display to show state of object"""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        cls_name = self.__class__.__name__
        arrstr = self.values.__repr__()
        out = f"{cls_name}({modulestr}{self.name}):\n{arrstr}"
        return out

    def to_df(self):
        """Convert to a pandas dataframe"""
        return pd.DataFrame({self.name: self.values})


class StateVariables(ss.ndict):
    """
    Container for holding multiple state variables.
    
    Inherits from starsim.ndict to leverage starsim's nested dictionary capabilities.
    
    Args:
        module (str): Name of the parent module.
        strict (bool): Whether to enforce strict key validation.
    """
    
    def __init__(self, module: str, strict: bool = True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict, *args, **kwargs)
        self.module = module
        return
    
    def append(self, arg, key: str = None):
        """
        Append a state variable to the container.
        
        Args:
            arg (StateVariable or dict): The state variable to append or its parameters.
            key (str): Optional key name; if not provided, the state's name is used.
        """
        if isinstance(arg, dict):
            state_var = StateVariable(module=self.module, **arg)
        elif isinstance(arg, StateVariable):
            state_var = arg
        else:
            errormsg = f"Cannot append object of type {type(arg)} to StateVariables"
            raise TypeError(errormsg)
        
        if key is None:
            key = state_var.name
        if state_var.module != self.module:
            state_var.module = self.module
        super().append(state_var, key=key)
        return
    
    def to_df(self):
        """
        Convert all state variables to a single dataframe.
        
        Returns:
            pd.DataFrame: Dataframe containing all state variables.
        """
        dfs = [state_var.to_df() for state_var in self.values() if isinstance(state_var, StateVariable)]
        if dfs:
            df = pd.concat(dfs, axis=1)
        else:
            df = pd.DataFrame()
        return df

    def __repr__(self, *args, **kwargs):
        """Custom representation"""
        return super().__repr__(*args, **kwargs)

    def plot(self, figsize=(10, 6), **kwargs):
        """
        Plot all state variables.
        
        Args:
            figsize (tuple): Size of the plot.
            kwargs: Additional keyword arguments for matplotlib.
        """
        df = self.to_df()
        if df.empty:
            ss.warn("No state variables to plot.")
            return
        
        ax = df.plot(figsize=figsize, **kwargs)
        ax.set_title(f"State Variables for Module '{self.module}'")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        plt.legend(title="State Variables")
        plt.tight_layout()
        return plt.gcf()  # Return the current figure


# Example Usage
if __name__ == "__main__":
    # Initialize a pattern
    pattern = Pattern(
        equation="a + var * b",
        name="linear_trend",
        pars={'a': 2, 'b': 0.5},
        debug=True
    )
    
    # Evaluate the pattern
    var_values = np.arange(0, 10, 1)
    pattern_values = pattern(var=var_values)
    print(f"Pattern Values: {pattern_values}")
    
    # Initialize state variables
    state_vars = StateVariables(module="demo_module")
    state_vars.append({'name': 'population_growth', 'shape': len(var_values), 'scale': True})
    
    # Assign pattern values to state variables
    state_vars['population_growth'].values = pattern_values
    
    # Display state variables
    print(state_vars)
    
    # Plot state variables
    state_vars.plot()
    plt.show()
