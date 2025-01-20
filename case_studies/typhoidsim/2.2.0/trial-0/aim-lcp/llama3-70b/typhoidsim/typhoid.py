import numpy as np
import typhoidsim.utils as tyu # human

def infection_probability(module, sim, uids):
    """
    Calculate the probability of infection for each individual in uids.

    Args:
        module: a startsim (disease) Module
        sim: the starsim Sim object (fully initialised)
        uids: the uids of the eligible people

    Returns:
        prob_infection (array): array of probabilities for every agent in uids.
    """
    # Calculate infection probability based on age and other factors
    prob_infection = np.zeros(len(uids))
    # ... implementation ...
    return prob_infection


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from unexposed to susceptible.
    From Gauld et al 2018, Fig. 2B.

    Args:
        module: a startsim (disease) Module
        sim: the starsim Sim object (fully initialised)
        uids: the uids of the eligible people

    Returns:
        p_sus (array): array of probabilities for every agent in uids.
    """
    # Define age anniversaries and corresponding probability values
    age_anniversaries = np.array([0.5, 3.0, 6.0])
    prob_values = np.array([0.14, 0.29, 0.61])

    # Initialize probability array
    p_sus = np.zeros(len(uids))

    # Loop through each age anniversary and update probabilities accordingly
    for age_anniv, prob in zip(age_anniversaries, prob_values):
        became_age = _detect_age_anniversary(sim, age_anniv)
        p_sus[became_age] = module.pars.p_unexp2sus(prob, uids[became_age]).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age anniversary.

    Returns Boolean array
    """
    reached_anniv = (((sim.people.age - sim.dt) < age_anniversary) &
                      (sim.people.age >= age_anniversary))
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect who had their birthdays. Assumes the time step dt is less than or equal to 1.

    Returns Boolean array
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter assigned to the age bin.

    Args:
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin. Should be of length age_bin_edges - 1.

    Returns:
        age_bin_function (callable): A function that takes an age and returns the parameter value for the bin that the age falls into.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
