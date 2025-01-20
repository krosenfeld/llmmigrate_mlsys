
class Vaccination:
    def __init__(self, prob, dose_interval):
        self.prob = prob
        self.dose_interval = dose_interval

    def check_eligibility(self, people):
        # Check eligibility by age for first dose
        pass

    def administer_vaccine(self, people, uids):
        # Update people's state and dates
        pass

class BlockingVaccine(Vaccination):
    def __init__(self, prob, dose_interval, efficacy=1.0):
        super().__init__(prob, dose_interval)
        self.efficacy = efficacy

    def administer_vaccine(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.efficacy * people.typhoid.immunity[uids]

class LeakyVaccine(Vaccination):
    def __init__(self, prob, dose_interval, efficacy=0.9, leaky=True):
        super().__init__(prob, dose_interval)
        self.efficacy = efficacy
        self.leaky = leaky

    def administer_vaccine(self, people, uids):
        if self.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.efficacy, len(uids))
