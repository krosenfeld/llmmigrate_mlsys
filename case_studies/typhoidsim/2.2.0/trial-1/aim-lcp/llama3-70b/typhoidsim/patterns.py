
import numpy as np

class Pattern:
    def __init__(self, equation, pars):
        self.equation = equation
        self.pars = pars

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.pars)

class LinearPattern(Pattern):
    def __init__(self, a=1.0, b=0.0):
        super().__init__("a * var + b", {"a": a, "b": b})

class StateVariable(np.ndarray):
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

class StateVariables(dict):
    def __init__(self, module, strict=True):
        super().__init__()
        self._module = module

    def append(self, arg, key=None):
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        else:
            state_variable = arg
        if state_variable.module != self._module:
            state_variable.module = self._module

        super().__setitem__(key, state_variable)

    def to_df(self):
        pass

    def __repr__(self):
        return super().__repr__()

    def plot(self):
        pass
