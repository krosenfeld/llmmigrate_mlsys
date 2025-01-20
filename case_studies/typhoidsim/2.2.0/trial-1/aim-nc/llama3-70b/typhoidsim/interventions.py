
class Vaccination(ss.Intervention):
    def __init__(self, prob_vax, dose_interval, vaccine_efficacy):
        self.prob_vax = prob_vax
        self.dose_interval = dose_interval
        self.vaccine_efficacy = vaccine_efficacy

    def apply(self, pop, ti):
        is_eligible = pop.age >= 1  # adjust age eligibility as needed
        new_accept_uids = ss.random_filter(is_eligible, self.prob_vax[ti])
        pop.vaccinated[new_accept_uids] = True
        pop.t_vaccinated[new_accept_uids] = ti
        pop.a_vaccinated[new_accept_uids] = pop.age[new_accept_uids]
        pop.n_doses[new_accept_uids] = 1
        pop.t_to_booster[new_accept_uids] = self.dose_interval

        # booster dose logic
        is_eligible_booster = (pop.vaccinated) & (pop.n_doses == 1) & (pop.t_to_booster <= 0)
        new_booster_uids = ss.random_filter(is_eligible_booster, self.prob_vax[ti])
        pop.t_vaccinated[new_booster_uids] = ti
        pop.a_vaccinated[new_booster_uids] = pop.age[new_booster_uids]
        pop.t_to_booster[new_booster_uids] = np.inf
        pop.n_doses[new_booster_uids] += 1

        # update immunity
        vaccinated_uids = pop.vaccinated.uids
        pop.immunity[vaccinated_uids] = 1 - self.vaccine_efficacy * pop.immunity[vaccinated_uids]

class TyphoidVaccine(ss.Product):
    def __init__(self, efficacy, leaky=True):
        self.efficacy = efficacy
        self.leaky = leaky

    def administer(self, people, uids):
        if self.leaky:
            people.immunity[uids] *= 1 - self.efficacy
        else:
            people.immunity[uids] *= np.random.binomial(1, 1 - self.efficacy, len(uids))
