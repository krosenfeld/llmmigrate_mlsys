
class StarsimModule:
    def __init__(self, params):
        self.params = params

    def infection_probability(self, sim, uids):
        # implementation of infection probability calculation
        pass

    def unexp2sus_childhood_prob_function_gauld2018(self, sim, uids):
        # implementation of unexposed to susceptible transition probability
        pass


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary.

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
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin.
            Should be the same length as age_bin_edges - 1.

    Returns:
        age_bin_function (callable): A function that takes an age
            and returns the parameter value for the bin that the age falls into.
    """
    def age_stratified_parameter(age):
        bin_index = digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter


def digitize_ages(ages, bin_edges):
    # implementation of digitize ages function
    pass
