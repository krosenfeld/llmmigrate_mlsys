
import numpy as np

class Pattern:
    def __init__(self, name, shape, dtype=None):
        self.name = name
        self.shape = shape
        self.dtype = dtype

    def __repr__(self):
        return f"{self.__class__.__name__}({self.name!r}, shape={self.shape!r}, dtype={self.dtype!r})"

class StateVariable(np.ndarray):
    def __new__(cls, module, name, shape, dtype=None):
        obj = super().__new__(cls, shape=shape, dtype=dtype)
        obj.module = module
        obj.name = name
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.module = getattr(obj, "module", None)
        self.name = getattr(obj, "name", None)

class StateVariables:
    def __init__(self, module, strict=True):
        self._module = module
        self._data = {}

    def append(self, arg, key=None):
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        else:
            state_variable = arg
        if state_variable.module != self._module:
            state_variable.module = self._module

        self._data[key or state_variable.name] = state_variable

    def to_df(self):
        # TO DO: implement to_df method
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}({self._module!r})"

class Equation:
    def __init__(self, equation, pars=None):
        self.equation = equation
        self.pars = pars or {}

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.pars)

class Linear(Equation):
    def __init__(self, a=1.0, b=0.0):
        super().__init__("a * var + b", {"a": a, "b": b})
