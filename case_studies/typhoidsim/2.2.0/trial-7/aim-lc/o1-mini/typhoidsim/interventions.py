
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaign that finds eligible people) and also products.
"""
import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# Interventions
# Diagnostics
__all__  = ['base_test']
# Treatments applied to people
__all__ += ['acute_treatment', 'infection_clearence', 'vaccination_with_waning']
# Interventions applied to the environment or environmental transmission
__all__ += [
    'shedding_reduction', 'environmental_cleanup', 
    'environmental_exposure_reduction',
    'environmental_seasonality', 'environmental_trapezoidal_modulation'
]
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += [
    'infectiousness_redux', 'infectiousness_clearence', 
    'blocking_vaccine', 'typhoid_vaccine'
]


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    For instance, Infectiousness is constant throughout the acute duration and is
    determined TAI (Typhoid Acute Infectiousness). This is mediated by the
    product's treatment multiplier when an individual seeks treatment.
    For an agent who sought and received treatment,
    from treatment day to the end of the stage, its new infectiousness level is
    I(Acute) = TAI * product treatment multiplier

    The basic mechanics of this treatment are:
    1. Find candidate agents:
       - a. New candidates: acute agents who are untreated and would
            seek treatment today
       - b. Previous candidates: acute agents under treatment continue to
            be under treatment until they are no longer acute
    2. Of the ones that are eligible to 'seek' treatment today, decide who
         does and who doesn't receive treatment
    3. Treat new candidates
    4. Count how many people receive treatment today
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Number Treated'),
            ss.Result('n_started_tr', dtype=int, label='Number Started Treatment')
        )
        self.initialized = True
        return

    def step(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
            # How many accepted and started treatment today
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        acute_uids = (sim.people.typhoid.acute).uids
        # Those who would seek treatment today
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "infectiousness_clearence" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level at every timestep.
    
    The basic mechanics of this treatment are:
    1. Find candidate agents:
       - a. New candidates: infected agents
       - b. Previous candidates: people under treatment continue to
            be under treatment until they are no longer infected.
    2. Treat new candidates AND patients under treatment
    3. Count how many people receive treatment today and how many NEW started treatment today
    """
    
    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Were Treated'),
            ss.Result('n_started_tr', dtype=int, label='Started Treatment'),
            ss.Result('n_cleared', dtype=int, label='Infections Cleared')
        )
        self.initialized = True
        return

    def step(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in [
                "prepatent",
                "acute",
                "subclinical",
                "chronic",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            # Update results
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        infected_uids = (sim.people.typhoid.infected).uids

        # Those who are under treatment
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        # and still are in the acute stage
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return
    
    
class infectiousness_clearence(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # in fraction of infectiousness CFUs per day that are cleared
        self.update_pars(pars, **kwargs)
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return
    
    def administer(self, sim, uids):
        # Estimate how many CFUs are cleared in one timestep
        clearence = (
            sim.people.typhoid.infectiousness[uids] 
            * (self.pars.clearence_rate / day2year) 
            * sim.dt
        )
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning.
    NOTE: this case is a bit special because it aggregates vaccine protection and the immune
    system. Immunity waning could be handled in the disease, or there could be a module that is
    called immune_system and it could have different responses depending on the product.
    Maybe it's the job for a connector?

    Args:
         prob           (float/arr) : probability of eligible population getting vaccinated, by default it is interpreted as an annual probability
         annual_prob    (bool)      : whether prob represents an annual probability or a per-time-step probability
         booster_prob   (float)     : conditional probability of receiving a booster dose given that an individual has received their first dose
         dose_interval  (float)     : the interval of time in years between an individual receiving their first dose and their booster
         age_pars       (dict)      : a dictionary with min_age and max_age to determine the age group who is eligible
         label          (str)       : the name of vaccination strategy
         kwargs         (dict)      : passed to Intervention()
    """
    def __init__(
        self, 
        *args, 
        booster_prob=0.0, 
        dose_interval=None, 
        label=None, 
        age_pars=None, 
        debug=False, 
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = ss.bernoulli(p=booster_prob) if isinstance(booster_prob, Number) else booster_prob
        self.dose_interval = dose_interval  # number of years between 1st dose and booster dose
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)  # time (year) of vaccination
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)  # age at vaccination
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)  # time until needing the booster
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('immunity', dtype=float, label='Acquired Immunity')
        )
        return

    def apply(self, sim):
        """
        Deliver the vaccination by finding who's eligible, vaccinating them, and
        handling boosters if applicable.
        """
        vaccinated_uids = self.vaccinated.uids
        if self.start_year <= sim.year <= self.end_year:
            # Update booster timers
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt

            # Determine current timestep index
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti]  # Probability of vaccination this timestep

            # Find eligible individuals
            eligible_uids = self.check_eligibility(sim)
            is_eligible_not_vax = eligible_uids & ~self.vaccinated

            # Vaccinate eligible individuals
            self.coverage_dist.set(p=self.prob[ti])
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            newly_vaccinated = len(new_accept_uids)
            if newly_vaccinated:
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval   # Set timer for booster

            # Handle booster vaccinations
            if hasattr(self, 'booster_prob') and self.booster_prob is not None:
                booster_prob = self.booster_prob.rvs(sim.year)
                if booster_prob > 0.0:
                    is_eligible_booster = (
                        self.vaccinated 
                        & (self.n_doses == 1) 
                        & (self.t_to_booster <= 0.0)
                    )
                    self.coverage_dist.set(p=booster_prob)
                    new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                    self.t_vaccinated[new_booster_uids] = sim.year
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf  # Reset timer after booster
                    self.n_doses[new_booster_uids] += 1

            # Update immunity based on vaccinations
            vaccinated_uids = self.vaccinated.uids
            self.update_acquired_immunity(sim, vaccinated_uids)
            sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

            # Log results if in debug mode
            if self.debug:
                self.results['immunity'][ti] = sim.diseases.typhoid.immunity_acquired.copy()
        return

    def get_eligible(self, sim):
        """
        Get candidates for vaccination on this timestep. This includes new candidates
        and individuals eligible for boosters.
        """
        # TODO: use self.eligibility
        # Find eligible individuals based on age criteria
        eligible_uids = self.eligibility(sim)
        return eligible_uids, []  # No previous candidates in this implementation

    def update_acquired_immunity(self, sim, uids):
        """
        Update the acquired immunity of vaccinated individuals, accounting for waning.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time of vaccination
        a_vaccinated = self.a_vaccinated[uids]  # Age at vaccination
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay), 
            a_min=0.0, 
            a_max=1.0
        )
        return


# -- Products
class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=1.0,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return
    
    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Apply trial-based efficacy where each vaccinated individual has a chance to be fully protected
            protection = self.pars.efficacy
            success = ss.bernoulli(p=protection).filter(uids)
            people.typhoid.rel_sus[success] = 0.0
        return


class typhoid_vaccine(ss.Vx):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected.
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
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Apply trial-based efficacy where each vaccinated individual has a chance to be fully protected
            protection = self.pars.efficacy
            success = ss.bernoulli(p=protection).filter(uids)
            people.typhoid.rel_sus[success] = 0.0
        return
