
class Equation(ss.DataClass):
    equation: str
    pars: dict = ss.Field(default_factory=dict)

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.pars)


class Linear(Equation):
    equation: str = "a * var + b"
    pars: dict = ss.Field(default_factory=lambda: {"a": 1.0, "b": 0.0})


class Pattern(ss.DataClass):
    name: str
    module: str
    shape: tuple
    dtype: type
    scale: float

    def __repr__(self):
        return f"Pattern({self.name}, {self.module}, {self.shape}, {self.dtype}, {self.scale})"


class StateVariable(ss.DataClass):
    name: str
    module: str
    shape: tuple
    dtype: type
    scale: float

    def __repr__(self):
        return f"StateVariable({self.name}, {self.module}, {self.shape}, {self.dtype}, {self.scale})"


class StateVariables(ss.ndict):
    def __init__(self, module, strict=True, *args, **kwargs):
        super().__init__(type=StateVariable, strict=strict)
        self._module = module

    def append(self, arg, key=None):
        if isinstance(arg, (list, tuple)):
            state_variable = StateVariable(module=self._module, *arg)
        elif isinstance(arg, dict):
            state_variable = StateVariable(module=self._module, **arg)
        else:
            state_variable = arg
        super().append(state_variable, key=key)

    def to_df(self):
        pass

    def __repr__(self, *args, **kwargs):
        return super().__repr__(*args, **kwargs)

    def plot(self):
        pass
