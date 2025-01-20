
import numpy as np
from startsim import bernoulli, digitize_ages

class DiseaseModule:
    def __init__(self):
        self.pars = {
            'p_unexp2sus_6m': 0.14,
            'p_unexp2sus_3y': 0.29,
            'p_unexp2sus_6y': 0.61
        }

def infection_prob_function(module, sim, uids):
    # ...
    return np.random.uniform(0, 1, len(uids)) < module.pars['infection_prob']

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    age_bin_edges = np.array([0, 0.5, 3, 6])
    par_bin_values = np.array([module.pars['p_unexp2sus_6m'], 
                              module.pars['p_unexp2sus_3y'], 
                              module.pars['p_unexp2sus_6y']])
    
    age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
    return np.array([age_stratified_parameter(age) for age in sim.people.age[uids]])

def _detect_age_anniversary(sim, age_anniversary):
    return (((sim.people.age - sim.dt) < age_anniversary) & 
            (sim.people.age >= age_anniversary))

def _detect_birthday(sim):
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    return (current_int_age.astype(int) - prev_int_age.astype(int)) == 1

def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    def age_stratified_parameter(age):
        bin_index = digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter
