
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

__all__ = ["Pattern", "StateVariable"]

from functools import partial


class Pattern(ss.Dist):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. It leverages starsim's Dist class
    to integrate seamlessly with the distribution handling mechanisms.

    Args:
        equation (str): required; a simple string that defines the pattern
                        as a function of 'var'.
        name (str): the name for this particular pattern (e.g., "seasonal_modulation_exposure").
        pars (dict): parameters for the equation, passed as keyword arguments.
        sim (Sim): the simulation instance; used to link with the simulation context.
        module (Module): the module instance; used to link with the parent module.
        debug (bool): whether to enable debug mode.

    **Examples**::
        # Define a linear pattern
        pattern = ss.Pattern(
            equation="a + var * b",
            name="linear_growth",
            pars={"a": 2, "b": 0.5}
        )
        y = pattern(var=np.array([1, 2, 3]))  # y = 2 + 0.5 * var
    """

    def __init__(
        self,
        equation: str,
        name: str = None,
        pars: dict = None,
        sim=None,
        module=None,
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(
            distname="pattern",
            equation=equation,
            name=name,
            pars=pars or {},
            sim=sim,
            module=module,
            debug=debug,
            **kwargs,
        )
        return

    def evaluate(self, var):
        """
        Evaluate the pattern based on the provided variable.

        Args:
            var (float or np.ndarray): The independent variable (e.g., time or age).

        Returns:
            np.ndarray: The evaluated pattern values.
        """
        if not self.initialized:
            raise ss.DistNotInitializedError(self)
        self._pars = sc.cp(self.pars)
        self._pars["var"] = var
        return ne.evaluate(self.equation, local_dict=self._pars)

    def generate_data(self, vmin=0, vmax=128, step=None):
        """
        Generate discrete data points based on the pattern equation.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size between values. If None, it uses a default granularity.

        Returns:
            tuple: Two flattened arrays representing the independent variable and the pattern outputs.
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
        var_name: str = "var",
        plot_kw: dict = None,
    ):
        """
        Plot the pattern based on the equation and parameters.

        Args:
            data_kw (dict, optional): Keyword arguments for data generation.
            fig_kw (dict, optional): Keyword arguments for figure configuration.
            var_name (str, optional): Label for the independent variable axis.
            plot_kw (dict, optional): Keyword arguments for the plot styling.

        Returns:
            matplotlib.figure.Figure: The plot figure.
        """
        fig_kw = sc.mergedicts({"figsize": (8, 6)}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "color": "blue"}, plot_kw or {})

        fig, ax = plt.subplots(**fig_kw)
        x, y = self.generate_data(**(data_kw or {}))
        ax.plot(x, y, **plot_kw)
        ax.set_title(str(self))
        ax.set_xlabel(var_name)
        ax.set_ylabel(f"Output: {self.equation}")
        ax.grid(True)
        sc.commaticks(ax)
        plt.tight_layout()
        return ss.return_fig(fig)


class StateVariable(ss.FloatArr):
    """
    A state variable representing an internal state of the simulation module.
    It leverages starsim's FloatArr for efficient array handling and compatibility.

    Args:
        name (str): The name of the state variable (e.g., "age").
        label (str, optional): A human-readable label for the state variable.
        default (float or callable, optional): The default value or a callable to generate initial values.
        dtype (class, optional): The data type of the array (default is starsim.float).
    """

    def __init__(
        self,
        name: str,
        label: str = None,
        default: float = None,
        dtype=ss.dtypes.float,
        **kwargs,
    ):
        super().__init__(
            name=name, dtype=dtype, default=default, label=label, **kwargs
        )
        return

    def __repr__(self):
        """Custom display to show state of object"""
        return super().__repr__()


class StateVariables(ss.StateVariables):
    """
    Container for multiple state variables within a simulation module.
    Inherits from starsim's StateVariables for efficient handling.

    Args:
        module (str): The name of the parent module.
        strict (bool): Whether to disallow adding new keys not defined in the container.
    """

    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(module=module, strict=strict, *args, **kwargs)
        return

    def __repr__(self, *args, **kwargs):
        """ Custom representation for StateVariables """
        return super().__repr__(*args, **kwargs)

    def disp(self):
        """ Print a full version of the state variables """
        return super().disp()


## ----------------- Vignettes of  Data Classes --------------------------- ####
# class Equation(DataClass):
#     equation = Field(
#         field_type=str,
#         label="Equation as a string",
#         doc=""" The equation in a format that can be interpreted by numexpr""",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters for this equation passed in a dictionary.",
#         default=lambda: {},
#         doc="""Should be a list of the parameters and their meaning, Traits
#                 should be able to take defaults and sensible ranges from any
#                 traited information that was provided.""",
#     )
#
#     def evaluate(self, var):
#         """
#         Generate a discrete representation of the equation for the domain
#         represented by ``var`` (or x).
#
#         The argument ``var`` can represent time, or age. It can be be a
#         single number, a numpy.ndarray or pandas series???
#         """
#         return ne.evaluate(self.equation, global_dict=self.pars)
#
#
# class Linear(Equation):
#     """
#     A linear equation. The idea is that would be to use it as ss.Distributions
#     are used. IE,
#
#     class MyModule:
#     ...
#     self.pars = {
#     my_parameter=ss.Linear()
#     }
#
#      my_parameter.evaluate(ti) or my_parameter(ti)
#      my_parameter.evaluate(age) or my_parameter(age)
#
#     """
#
#     equation = Field(
#         label="Linear Equation",
#         default="a * var + b",
#         doc=""":math:`result = a * x + b`""",
#     )
#
#     pars = Field(
#         field_type=dict,
#         label="Parameters of a linear function",
#         default=lambda: {"a": 1.0, "b": 0.0},
#     )
