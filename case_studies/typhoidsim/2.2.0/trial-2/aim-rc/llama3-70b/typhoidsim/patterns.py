
class Pattern:
    def __init__(self, equation: str, parameters: dict):
        self.equation = equation
        self.parameters = parameters

    def evaluate(self, var):
        return ne.evaluate(self.equation, global_dict=self.parameters)
