import starsim as ss # human
import numpy as np # human

class Vaccination(ss.Intervention):
    def __init__(self, vaccine_type, **kwargs):
        super().__init__(**kwargs)
        self.vaccine_type = vaccine_type
        if vaccine_type == 'starsim':
            self.product = blocking_vaccine()
        elif vaccine_type == 'typhoid':
            self.product = typhoid_vaccine()
        else:
            raise ValueError("Invalid vaccine type")

    def apply(self, people, t):
        uids = people.uids
        if self.vaccine_type == 'starsim':
            self.product.administer(people, uids)
            # Update acquired immunity
            people.typhoid.immunity_acquired[uids] = 1.0 - people.typhoid.rel_sus[uids]
        elif self.vaccine_type == 'typhoid':
            self.product.administer(people, uids)

class blocking_vaccine(ss.Product):
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]

class typhoid_vaccine(ss.Vx):
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
