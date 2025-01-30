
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

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable", "StateVariables"]


class Pattern(ss.Dist):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Integrates with Starsim's distribution framework.

    Args:
        equation (str): A string defining the pattern as a function of 'var', e.g., "a + var * b"
        pattern_name (str, optional): The name for this class of pattern (e.g., "temporal")
        name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure")
        sim (Sim, optional): The simulation instance, used for accessing simulation parameters
        module (Module, optional): The module instance this pattern is associated with
        debug (bool, optional): If True, enable debug mode
        **kwargs: Additional parameters for the pattern

    **Examples**::
        pattern = ss.Pattern("a + var * b", pars={'a':2, 'b': 0})
        res = pattern(var=5)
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
        # Initialize the superclass with a dummy distribution name
        super().__init__(distname='pattern', **kwargs)
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
        self.debug = debug

        # Link to sim and module
        self.link_sim(sim)
        self.link_module(module)

        # Validate the equation
        self.validate_equation()

        self.initialized = True
        return

    def validate_equation(self):
        """
        Validate the equation string for compatibility with numexpr.
        """
        try:
            test_result = ne.evaluate(self.equation, {"var": 1, **self.pars})
        except Exception as e:
            raise ValueError(f"Invalid equation '{self.equation}': {e}")
        if self.debug:
            print(f"Validated equation '{self.equation}' with test result: {test_result}")
        return

    def rvs(self, size=1, var=None, **kwargs):
        """
        Generate values by evaluating the equation based on 'var'.

        Args:
            size (int or tuple, optional): Number of values to generate
            var (float or array-like): The independent variable(s) for evaluation
            **kwargs: Additional parameters

        Returns:
            np.ndarray: Evaluated values
        """
        if var is None:
            raise ValueError("Variable 'var' must be provided for Pattern rvs()")
        
        # Ensure var is array-like
        var = np.atleast_1d(var)
        if var.size != size and size != 1:
            raise ValueError(f"Size {size} does not match the size of 'var' provided ({var.size})")
        
        # Update parameters with 'var'
        local_dict = sc.dcp(self.pars)
        local_dict['var'] = var

        # Evaluate the equation
        try:
            result = ne.evaluate(self.equation, local_dict=local_dict)
        except Exception as e:
            raise ValueError(f"Error evaluating equation '{self.equation}' with var={var}: {e}")

        if self.debug:
            print(f"Evaluated equation '{self.equation}' with var={var}: {result}")

        return result

    def ppf(self, rands):
        """
        Percent point function is not applicable for deterministic patterns.

        Args:
            rands (array-like): Random numbers

        Raises:
            NotImplementedError: Always, since PPF is not defined for Pattern.
        """
        raise NotImplementedError("PPF is not implemented for Pattern.")

    def to_json(self):
        """
        Export the Pattern to a JSON-compatible dictionary.

        Returns:
            dict: JSON representation of the Pattern
        """
        out = dict(
            classname = self.__class__.__name__,
            equation = self.equation,
            pars = sc.jsonify(self.pars),
            name = self.name,
            pattern_name = self.pattern_name,
        )
        return out


class StateVariable(ss.State):
    """
    Generic state variable class for storing internal module states.

    Inherits from Starsim's State class to ensure compatibility with the Starsim framework.

    Args:
        name (str): The name of the state variable
        label (str, optional): A human-readable label for the state variable
        dtype (data-type, optional): The data type of the state variable
        default (any, optional): The default value for the state variable
        people (ss.People, optional): The People instance to link with
    """

    def __init__(self, name, label=None, dtype=float, default=None, people=None):
        super().__init__(name=name, dtype=dtype, default=default, label=label, people=people)
        return

    def to_json(self):
        """
        Export the StateVariable to a JSON-compatible dictionary.

        Returns:
            dict: JSON representation of the StateVariable
        """
        out = dict(
            classname = self.__class__.__name__,
            name = self.name,
            label = self.label,
            dtype = str(self.dtype),
            default = self.default,
            values = sc.jsonify(self.values),
        )
        return out


class StateVariables(ss.StateVariables):
    """
    Container for managing multiple StateVariable instances within a module.

    Inherits from Starsim's StateVariables class to ensure compatibility.

    Args:
        module (ss.Module): The module to which these state variables belong
        strict (bool, optional): If True, restrict additions to predefined types
    """

    def __init__(self, module: ss.Module, strict: bool = True, *args, **kwargs):
        super().__init__(module=module, strict=strict, *args, **kwargs)
        return

    def append(self, arg, key=None):
        """
        Append a new StateVariable to the container.

        Args:
            arg (StateVariable or dict): The StateVariable instance or a dictionary of parameters
            key (str, optional): The key associated with the StateVariable
        """
        if isinstance(arg, dict):
            arg = ss.State(**arg)
        elif not isinstance(arg, ss.State):
            raise TypeError("Only StateVariable instances or dictionaries can be appended.")
        
        super().append(arg, key=key)
        return

    def to_json(self):
        """
        Export all StateVariables to JSON-compatible dictionaries.

        Returns:
            dict: JSON representation of all StateVariables
        """
        out = {k: v.to_json() for k, v in self.items()}
        return out
