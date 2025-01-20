import starsim as ss # human
import numpy as np # human

class vaccination(ss.Intervention):
    def __init__(self, prob_vaccination, vaccine_efficacy, dose_interval):
        self.prob_vaccination = prob_vaccination
        self.vaccine_efficacy = vaccine_efficacy
        self.dose_interval = dose_interval

    def apply(self, people, ti):
        vaccinated_uids = people.filter(lambda p: np.random.rand() < self.prob_vaccination)
        people.typhoid.rel_sus[vaccinated_uids] *= 1 - self.vaccine_efficacy
        people.typhoid.immunity[vaccinated_uids] += self.vaccine_efficacy
        return vaccinated_uids


class booster_vaccination(ss.Intervention):
    def __init__(self, prob_booster, dose_interval):
        self.prob_booster = prob_booster
        self.dose_interval = dose_interval

    def apply(self, people, ti):
        eligible_uids = people.filter(lambda p: p.typhoid.immunity > 0 and p.age >= self.dose_interval)
        boosted_uids = eligible_uids.filter(lambda p: np.random.rand() < self.prob_booster)
        people.typhoid.rel_sus[boosted_uids] *= 1 - 0.9  # assume 90% efficacy for booster
        people.typhoid.immunity[boosted_uids] += 0.9
        return boosted_uids


class typhoid_model(ss.Model):
    def __init__(self, name, people, vaccination, booster_vaccination):
        super().__init__(name)
        self.people = people
        self.vaccination = vaccination
        self.booster_vaccination = booster_vaccination

    def setup(self):
        self.people.typhoid.rel_sus[:] = 1.0
        self.people.typhoid.immunity[:] = 0.0

    def time_step(self, ti):
        vaccinated_uids = self.vaccination.apply(self.people, ti)
        boosted_uids = self.booster_vaccination.apply(self.people, ti)

# Example usage:
people = ss.Population(size=10000)
vaccination = vaccination(prob_vaccination=0.5, vaccine_efficacy=0.9, dose_interval=10)
booster_vaccination = booster_vaccination(prob_booster=0.3, dose_interval=20)
model = typhoid_model("Typhoid Model", people, vaccination, booster_vaccination)
model.run(ti=100)
