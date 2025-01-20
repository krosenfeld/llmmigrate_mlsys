
class Vaccination(ss.Product):
    """
    Base class for vaccination products.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)

    def administer(self, people: ss.People, uids: np.ndarray) -> None:
        """Apply the vaccine to the requested uids."""
        raise NotImplementedError


class BlockingVaccine(Vaccination):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure.
    """

    def administer(self, people: ss.People, uids: np.ndarray) -> None:
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]


class TyphoidVaccine(Vaccination):
    """
    Create a vaccine product that affects the probability of infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)

    def administer(self, people: ss.People, uids: np.ndarray) -> None:
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))


class StarsimVaccineUpdate:
    """
    Update to the starsim (ss) library.
    """

    def __init__(self):
        pass

    def update(self, ss: ss.Starsim) -> None:
        # TODO: implement update logic
        pass


class VaccinationSchedule:
    """
    Schedule for vaccinations.
    """

    def __init__(self, vaccine: Vaccination, prob: float, dose_interval: float):
        self.vaccine = vaccine
        self.prob = prob
        self.dose_interval = dose_interval

    def check_eligibility(self, people: ss.People) -> np.ndarray:
        # TODO: implement eligibility logic
        pass

    def administer_vaccine(self, people: ss.People, uids: np.ndarray) -> None:
        self.vaccine.administer(people, uids)
