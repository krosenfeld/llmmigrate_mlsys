
class Vaccination(ss.Product):
    """Base class for vaccination products."""

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)

    def administer(self, people: ss.Population, uids: np.ndarray) -> None:
        """Apply the vaccine to the requested uids."""
        pass


class BlockingVaccine(Vaccination):
    """Acquisition blocking vaccine that impacts overall probability of infection after exposure."""

    def administer(self, people: ss.Population, uids: np.ndarray) -> None:
        """Apply the vaccine to the requested uids."""
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]


class TyphoidVaccine(Vaccination):
    """Create a vaccine product that affects the probability of infection."""

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)

    def administer(self, people: ss.Population, uids: np.ndarray) -> None:
        """Apply the vaccine to the requested uids."""
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))


class VaccinationStrategy(ss.Strategy):
    """Base class for vaccination strategies."""

    def __init__(self, vaccine: Vaccination, *args, **kwargs):
        super().__init__()
        self.vaccine = vaccine

    def apply(self, people: ss.Population) -> None:
        """Apply the vaccination strategy to the population."""
        pass


class AgeBasedVaccination(VaccinationStrategy):
    """Age-based vaccination strategy."""

    def __init__(self, vaccine: Vaccination, age_range: tuple, *args, **kwargs):
        super().__init__(vaccine, *args, **kwargs)
        self.age_range = age_range

    def apply(self, people: ss.Population) -> None:
        """Apply the vaccination strategy to the population."""
        eligible_uids = np.where((people.age >= self.age_range[0]) & (people.age <= self.age_range[1]))[0]
        self.vaccine.administer(people, eligible_uids)


class StarsimVaccination(ss.Strategy):
    """Starsim-specific vaccination strategy."""

    def __init__(self, vaccine: Vaccination, *args, **kwargs):
        super().__init__()
        self.vaccine = vaccine

    def apply(self, people: ss.Population) -> None:
        """Apply the vaccination strategy to the population."""
        prob = self.get_vaccination_probability()
        eligible_uids = np.where(np.random.rand(len(people)) < prob)[0]
        self.vaccine.administer(people, eligible_uids)

    def get_vaccination_probability(self) -> float:
        """Get the probability of vaccination for this timestep."""
        # TO DO: implement logic to determine vaccination probability
        pass
