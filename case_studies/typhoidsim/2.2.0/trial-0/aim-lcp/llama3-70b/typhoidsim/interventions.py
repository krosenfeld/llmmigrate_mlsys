import starsim as ss # human
import numpy as np # human

class Vaccination(ss.Product):
    def __init__(self, prob_first_dose: float, prob_booster: float, dose_interval: float):
        self.prob_first_dose = prob_first_dose
        self.prob_booster = prob_booster
        self.dose_interval = dose_interval

    def administer(self, people, uids):
        # First dose logic
        is_eligible = self.check_eligibility(people)
        new_accept_uids = self.filter(is_eligible & ~self.vaccinated)
        if len(new_accept_uids):
            self.vaccinated[new_accept_uids] = True
            self.dose_dates[new_accept_uids] = people.time
            self.n_doses[new_accept_uids] = 1
            self.booster_timer[new_accept_uids] = self.dose_interval

        # Booster logic
        is_eligible_booster = self.vaccinated & (self.n_doses == 1) & (self.booster_timer <= 0)
        new_booster_uids = self.filter(is_eligible_booster)
        if len(new_booster_uids):
            self.dose_dates[new_booster_uids] = people.time
            self.n_doses[new_booster_uids] += 1
            self.booster_timer[new_booster_uids] = np.inf

        # Update acquired immunity
        self.update_acquired_immunity(people, self.vaccinated.uids)
        return self.vaccinated.uids


class BlockingVaccine(ss.Product):
    def __init__(self, efficacy: float):
        self.efficacy = efficacy

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.efficacy * people.typhoid.immunity[uids]
        return


class TyphoidVaccine(ss.Vx):
    def __init__(self, efficacy: float, leaky: bool = True):
        self.efficacy = efficacy
        self.leaky = leaky

    def administer(self, people, uids):
        if self.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.efficacy, len(uids))
        return
