
import numexpr as ne

class Pattern:
    def __init__(self, equation, pars):
        self.equation = equation
        self.pars = pars

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.pars)

class Linear(Pattern):
    def __init__(self, a=1.0, b=0.0):
        super().__init__("a * var + b", {"a": a, "b": b})

# ... other classes ...
