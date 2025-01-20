import numpy as np # human

def infection_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transistioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
    """
    ages = sim.people.age[uids]
    p_sus = np.zeros(len(uids))

    _6m = 0.5  # age in years
    _3y = 3.0  # age in years
    _6y = 6.0  # age in years

    became_6m = ages >= _6m
    became_3y = (ages >= _3y) & (ages < _6y)
    became_6y = ages >= _6y

    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)

    return p_sus
