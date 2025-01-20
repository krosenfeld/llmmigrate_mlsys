
class vaccination_strategy(ss.Strategy):
    def __init__(self, name, vaccine, prob_vaccinate, **kwargs):
        super().__init__(name, **kwargs)
        self.vaccine = vaccine
        self.prob_vaccinate = prob_vaccinate

    def apply(self, people, t, **kwargs):
        uids_to_vaccinate = ss.random_filter(people.alive, p=self.prob_vaccinate)
        self.vaccine.administer(people, uids_to_vaccinate)


class typhoid_vaccine(ss.Vaccine):
    def __init__(self, name, efficacy, leaky=True, **kwargs):
        super().__init__(name, **kwargs)
        self.efficacy = efficacy
        self.leaky = leaky

    def administer(self, people, uids):
        if self.leaky:
            people.immunity[uids] += self.efficacy
        else:
            people.immunity[uids] += np.random.binomial(1, self.efficacy, len(uids))


class acquired_immunity(ss.DiseaseState):
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)

    def update(self, people, t, **kwargs):
        # Update immunity based on vaccination status
        vaccinated_uids = people.vaccinated
        people.immunity[vaccinated_uids] *= 0.9  # decay rate


class typhoid_disease(ss.Disease):
    def __init__(self, name, rel_sus, **kwargs):
        super().__init__(name, **kwargs)
        self.rel_sus = rel_sus

    def update(self, people, t, **kwargs):
        # Update relative susceptibility based on immunity
        people.rel_sus[:] *= 1 - people.immunity


# Example usage:
vaccine = typhoid_vaccine("Typhoid Vaccine", efficacy=0.9)
strategy = vaccination_strategy("Vaccination Strategy", vaccine, prob_vaccinate=0.5)
disease = typhoid_disease("Typhoid Disease", rel_sus=np.ones(ss.pop_size))
acquired_immunity = acquired_immunity("Acquired Immunity")

ss.simulate(strategy=strategy, disease=disease, acquired_immunity=acquired_immunity)
