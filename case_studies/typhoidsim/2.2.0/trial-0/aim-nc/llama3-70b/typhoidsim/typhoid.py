
import numpy as np
import startsim as ss

class DiseaseModule(ss.Module):
    def __init__(self, name):
        super().__init__(name)

    def infection_prob_function(self, sim, uids):
        # implement your infection probability function here
        pass

    def unexp2sus_childhood_prob_function_gauld2018(self, sim, uids):
        p_sus = np.zeros(len(uids))

        _6m = 0.5  # age in years, assumes end of maternal antibodies at 6 months
        _3y = 3.0  # age in years
        _6y = 6.0  # age in years

        became_6m = _detect_age_anniversary(sim, _6m)
        became_3y = _detect_age_anniversary(sim, _3y)
        became_6y = _detect_age_anniversary(sim, _6y)

        p_sus[became_6m] = self.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
        p_sus[became_3y] = self.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
        p_sus[became_6y] = self.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)

        return p_sus

def _detect_age_anniversary(sim, age_anniversary):
    reached_anniv = (((sim.people.age - sim.dt) < age_anniversary) &
                      (sim.people.age >= age_anniversary))
    return reached_anniv

def _detect_birthday(sim):
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday

def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    def age_stratified_parameter(age):
        bin_index = np.digitize(age, age_bin_edges) - 1
        return par_bin_values[bin_index]

    return age_stratified_parameter

# example usage:
module = DiseaseModule("disease")
sim = ss.Sim()  # initialize a startsim simulation object
uids = sim.people.uids  # get the uids of all people in the simulation

infection_probabilities = module.infection_prob_function(sim, uids)
unexp2sus_probabilities = module.unexp2sus_childhood_prob_function_gauld2018(sim, uids)

# define parameter values for different age bins
age_bin_edges = np.array([0, 2, 5, 120])
par_bin_values = np.array([904.4, 240.9, 0.0])

stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
parameter_value = stratified_parameter(25)  # returns the parameter value for age 25
