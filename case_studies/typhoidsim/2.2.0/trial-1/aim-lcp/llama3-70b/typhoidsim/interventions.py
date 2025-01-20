
class Vaccination(ss.Intervention):
    """
    Base class for vaccinations.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        raise NotImplementedError


class BlockingVaccine(Vaccination):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure.
    """

    def administer(self, people, uids):
        """ Apply the vaccine to the requested uids. """
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class TyphoidVaccine(Vaccination):
    """
    Create a vaccine product that affects the probability of infection.
    """

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
        return


class VaccinationStrategy(ss.Strategy):
    """
    Base class for vaccination strategies.
    """

    def __init__(self, vaccine, pars=None, *args, **kwargs):
        super().__init__()
        self.vaccine = vaccine
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def apply(self, people, t):
        raise NotImplementedError


class StarsimVaccinationStrategy(VaccinationStrategy):
    """
    Vaccination strategy for the starsim library.
    """

    def __init__(self, vaccine, pars=None, *args, **kwargs):
        super().__init__(vaccine, pars=pars, *args, **kwargs)
        return

    def apply(self, people, t):
        # Select individuals to vaccinate
        uids = ...  # implement selection logic here
        self.vaccine.administer(people, uids)
        return


# Example usage:
vaccine = TyphoidVaccine()
strategy = StarsimVaccinationStrategy(vaccine)
