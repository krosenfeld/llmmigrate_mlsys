
import numpy as np

class StarsimModule:
    def __init__(self, pars):
        self.pars = pars

def infection_prob_function_gauld2018(module, sim, uids):
    # ... (rest of the function remains the same)

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    # ... (rest of the function remains the same)

def _detect_age_anniversary(sim, age_anniversary):
    # ... (rest of the function remains the same)

def _detect_birthday(sim):
    # ... (rest of the function remains the same)

def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    def age_stratified_parameter(age):
        bin_index = np.digitize(age, age_bin_edges) - 1
        return par_bin_values[bin_index]
    return age_stratified_parameter

# Example usage:
age_bin_edges = np.array([0, 2, 5, 120])
par_bin_values = np.array([904.4, 240.9, 0.0])
age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
print(age_stratified_parameter(25))  # should return 0.0
