
# FILENAME: starsim/patterns.py
""" Define pattern-handling classes compatible with the starsim library. """

import numpy as np
import numexpr as ne
import starsim as ss
import sciris as sc
from starsim.arrays import BaseArr

__all__ = ["Pattern", "StateVariable"]


class Pattern:
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Integrates with starsim's
    Distribution framework and module system.

    Args:
        equation (str): A string defining the pattern as a function of 'var'.
        pattern_name (str, optional): The name for this class of pattern (e.g., "temporal").
        name (str, optional): The name for this particular pattern (e.g., "seasonal_modulation_exposure").
        sim (Sim, optional): The simulation object; automatically linked during initialization.
        module (Module, optional): The module within the simulation; automatically linked during initialization.
        debug (bool, optional): If True, enables debug mode.
        **kwargs: Additional parameters for the pattern.

    Examples:
        pattern = ss.Pattern(
            equation="a + var * b",
            pars={'a': 2.0, 'b': 0.5}
        )
        result = pattern.evaluate(var=10)
    """

    def __init__(
        self,
        equation: str,
        pattern_name: str = None,
        name: str = None,
        sim: "ss.Sim" = None,
        module: "ss.Module" = None,
        debug: bool = False,
        **kwargs,
    ):
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name or equation
        self.pars = sc.objdict(kwargs)  # User-defined parameters
        self.module = module
        self.sim = sim
        self.debug = debug
        self._pars = None  # Validated and transformed parameters

        # Initialization flags
        self.trace = None  # Trace path within the parent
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
        """Allow the object to be called directly to evaluate the pattern."""
        return self.evaluate(var) if var is not None else None

    def disp(self):
        """Display the full state of the object."""
        return sc.pr(self)

    def show_state(self, output: bool = False):
        """Show the internal state of the object."""
        keys = ["pars", "equation", "ready"]
        data = {key: getattr(self, key) for key in keys}
        state_str = f"{self}"
        for key, val in data.items():
            state_str += f"\n{key:9s} = {val}"
        if output:
            return data
        else:
            print(state_str)
            return

    def validate_equation(self):
        """Perform basic validation on the equation."""
        # Basic validation: ensure 'var' is present
        if 'var' not in self.equation:
            errormsg = "The equation must contain the variable 'var'."
            raise ValueError(errormsg)
        # Additional validations can be added here
        return

    def set(self, *args, equation: str = None, **kwargs):
        """
        Set or update the equation and/or parameters of the pattern.

        Args:
            *args: Positional arguments corresponding to parameter values.
            equation (str, optional): New equation string.
            **kwargs: Keyword arguments corresponding to parameter values.
        """
        if equation:
            self.equation = equation
            self.validate_equation()
        if args:
            if kwargs:
                errormsg = (
                    "You can supply args or kwargs, but not both "
                    f"(args={len(args)}, kwargs={len(kwargs)})."
                )
                raise ValueError(errormsg)
            else:
                parkeys = list(self.pars.keys())
                for i, arg in enumerate(args):
                    if i < len(parkeys):
                        kwargs[parkeys[i]] = arg
        if kwargs:
            self.pars.update(kwargs)
        return

    def initialize(self, trace: str = None, module: "ss.Module" = None, sim: "ss.Sim" = None, force: bool = False):
        """
        Initialize the pattern by linking it to the simulation and module.

        Args:
            trace (str, optional): Trace path within the parent.
            module (Module, optional): Module within the simulation.
            sim (Sim, optional): Simulation object.
            force (bool, optional): Force re-initialization if already initialized.
        """
        if self.initialized and not force:
            msg = (
                f"Pattern {self} is already initialized. Use force=True to reinitialize."
            )
            ss.warn(msg)

        # Link to simulation and module
        self.link_sim(sim, overwrite=True)
        self.link_module(module, overwrite=True)

        self.ready = True
        self.initialized = True
        return self

    def link_sim(self, sim: "ss.Sim" = None, overwrite: bool = False):
        """
        Link the pattern to a simulation object.

        Args:
            sim (Sim, optional): Simulation object.
            overwrite (bool, optional): Overwrite existing simulation link if True.
        """
        if (not self.sim or overwrite) and sim is not None:
            self.sim = sim
        return

    def link_module(self, module: "ss.Module" = None, overwrite: bool = False):
        """
        Link the pattern to a module within the simulation.

        Args:
            module (Module, optional): Module within the simulation.
            overwrite (bool, optional): Overwrite existing module link if True.
        """
        if (not self.module or overwrite) and module is not None:
            self.module = module
        return

    def evaluate(self, var: float = None):
        """
        Evaluate the pattern equation based on the provided variable.

        Args:
            var (float): Independent variable (e.g., time, age).

        Returns:
            float: Result of the evaluated equation.
        """
        if var is None:
            errormsg = "Variable 'var' must be provided for evaluation."
            raise ValueError(errormsg)

        local_dict = sc.objdict(self.pars)
        local_dict['var'] = var
        result = ne.evaluate(self.equation, local_dict=local_dict)
        return result.item() if isinstance(result, np.ndarray) else result

    def generate_data(self, vmin: float = 0, vmax: float = 128, step: float = None):
        """
        Generate data points for plotting the pattern.

        Args:
            vmin (float): Minimum value of the independent variable.
            vmax (float): Maximum value of the independent variable.
            step (float, optional): Step size between data points. If None, uses default granularity.

        Returns:
            tuple: Arrays of (var, pattern_values).
        """
        if step is None:
            step = float(vmax - vmin) / ss.default_plot_granularity

        var = np.arange(vmin, vmax + step, step)
        y = self.evaluate(var)
        return var, y

    def plot(self, data_kw: dict = None, fig_kw: dict = None, var_name: str = "var"):
        """
        Plot the pattern over a specified range.

        Args:
            data_kw (dict, optional): Additional keyword arguments for data generation.
            fig_kw (dict, optional): Figure keyword arguments.
            var_name (str, optional): Label for the independent variable axis.

        Returns:
            Figure: Matplotlib figure object.
        """
        fig_kw = sc.mergedicts({"figsize": (8, 6)}, fig_kw)
        fig, ax = plt.subplots(**fig_kw)

        x, y = self.generate_data(**sc.mergedicts(data_kw))
        ax.plot(x, y, label=self.name)
        ax.set_title(self.full_label)
        ax.set_xlabel(var_name)
        ax.set_ylabel("Pattern Value")
        ax.legend()
        sc.commaticks(ax)
        plt.tight_layout()
        return ss.return_fig(fig)

    @property
    def full_label(self):
        """Generate a full label combining pattern name and specific pattern."""
        mod_label = f"{self.module.name}: " if self.module and hasattr(self.module, 'name') else ""
        return f"{mod_label}{self.name}"


class StateVariable(BaseArr):
    """
    A generic state variable container integrated with starsim's arrays framework.

    Args:
        module (str): Name of the parent module.
        name (str): Name of the state variable.
        shape (tuple): Shape of the state array.
        dtype (data type): Data type of the state array.
        scale (bool, optional): Whether the state variable scales with the population size.

    Examples:
        state_var = ss.StateVariable(
            module="hiv",
            name="infectious_count",
            shape=(10000,),
            dtype=int,
            scale=True
        )
    """

    def __init__(
        self,
        module: str,
        name: str,
        shape: tuple,
        dtype=np.float64,
        scale: bool = False,
    ):
        super().__init__(np.zeros(shape, dtype=dtype), shape, dtype=dtype)
        self.module = module
        self.name = name
        self.scale = scale
        return

    def __repr__(self):
        """Custom display to show state of object."""
        modulestr = f"{self.module}." if (self.module is not None) else ""
        arrstr = f"{self.name}: {self.values}"
        return f"ss.StateVariable({modulestr}{self.name}, dtype={self.dtype})\narray={arrstr}"

    def to_json(self):
        """Convert the StateVariable to a JSON-compatible dictionary."""
        return {
            "classname": self.__class__.__name__,
            "module": self.module,
            "name": self.name,
            "dtype": str(self.dtype),
            "values": self.values.tolist(),
            "scale": self.scale,
        }

    def update_scaled(self, scale_factor: float):
        """
        Update the state variable values based on a scale factor.

        Args:
            scale_factor (float): The factor by which to scale the state variable.
        """
        if self.scale:
            self.values *= scale_factor
        return


# Example usage integrated within a starsim module

# FILENAME: starsim/example_module.py
""" Example module demonstrating the integration of Pattern and StateVariable with starsim. """

import starsim as ss
import sciris as sc
from starsim.patterns import Pattern, StateVariable
from starsim.arrays import Arr
from starsim.base import Module


class ExampleModule(Module):
    """
    An example module illustrating the use of Pattern and StateVariable within starsim.

    Args:
        sim (Sim): The simulation object.
        name (str): Name of the module.
        **kwargs: Additional parameters.
    """

    def __init__(self, sim: "ss.Sim", name: str = "example", **kwargs):
        super().__init__(sim=sim, name=name, **kwargs)
        self.define_states(
            infectious_count=StateVariable(
                module=name,
                name="infectious_count",
                shape=(sim.pars.n_agents,),
                dtype=int,
                scale=True,
            )
        )
        self.define_pars(
            infectious_growth_pattern=ss.Pattern(
                equation="a * var + b",
                pars={"a": 0.1, "b": 5},
            )
        )
        return

    def init_post(self):
        """ Initialize post parameters after all modules are initialized."""
        super().init_post()
        # Initialize the pattern with simulation and module links
        self.pars.infectious_growth_pattern.initialize(
            sim=self.sim, module=self, force=True
        )
        return

    def step_state(self):
        """ Update the state variables based on the pattern."""
        current_time = self.sim.t.now("year")
        growth = self.pars.infectious_growth_pattern.evaluate(var=current_time)
        self.infectious_count += growth  # Example update
        return

    def finalize(self):
        """ Finalize the module after the simulation run."""
        super().finalize()
        # Any final calculations can be done here
        return
