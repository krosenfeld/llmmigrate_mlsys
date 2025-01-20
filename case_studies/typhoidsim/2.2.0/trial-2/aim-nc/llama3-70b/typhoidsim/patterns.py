
import starsim as ss
import numpy as np

class Equation(ss.DataClass):
    equation: str = ss.Field(label="Equation as a string", doc="""The equation in a format that can be interpreted by numexpr""")
    pars: dict = ss.Field(label="Parameters for this equation passed in a dictionary.", default=lambda: {})

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.pars)


class Linear(Equation):
    equation: str = ss.Field(label="Linear Equation", default="a * var + b", doc=""":math:`result = a * x + b`""")
    pars: dict = ss.Field(label="Parameters of a linear function", default=lambda: {"a": 1.0, "b": 0.0})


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

    def __array_wrap__(self, obj, **kwargs):
        if obj.shape == ():
            return obj[()]
        else:
            return super().__array_wrap__(obj, **kwargs)

    def to_df(self):
        return pd.DataFrame({self.name: self})


class StateVariables(ss.ndict):
    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        if hasattr(module, 'name'):
            module = module.name
        self._module = module
        return

    def append(self, arg, key=None):
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(self._module, **arg)
        else:
            state_variable = arg
        if state_variable.module != self._module:
            state_variable.module = self._module

        super().append(state_variable, key=key)
        return

    def to_df(self):
        pass

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        pass
