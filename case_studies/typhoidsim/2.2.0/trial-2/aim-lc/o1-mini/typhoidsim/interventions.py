
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaigns that find eligible people) and also products.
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
__all__ += ['shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
            'environmental_seasonality', 'environmental_trapezoidal_modulation']
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += ['infectiousness_redux', 'infectiousness_clearence', 'blocking_vaccine',
            'typhoid_vaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    For instance, Infectiousness is constant throughout the acute duration and is
    determined by TAI (Typhoid Acute Infectiousness). This is mediated by the
    product's treatment multiplier when an individual seeks treatment.
    For an agent who sought and received treatment,
    from treatment day to the end of the stage, its new infectiousness level is
    I(Acute) = TAI * product treatment multiplier

    The basic mechanics of this treatment are:
    - Find candidate agents:
        - new candidates: acute agents who are untreated and would seek treatment today
        - previous candidates: acute agents under treatment continue to be under treatment until they are no longer acute
    - Of the ones that are eligible to 'seek' treatment today, decide who does and who doesn't receive treatment
    - Treat new candidates
    - Count how many people receive treatment today
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = ss.FloatArr(prob, label='prob')  # Probability of being treated
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated')
        )
        return

    def step(self):
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][self.sim.ti] = newly_treated
        return receive_uids

    def get_eligible(self):
        acute_uids = self.sim.people.typhoid.acute.uids
        seeks_treatment = (self.sim.people.typhoid.ti_seek_trtmnt == self.sim.t.to('year')).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class InfectionClearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "infectiousness_clearence" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level at every timestep.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.define_results(
            ss.Result('n_tested', dtype=int, label='Number Treated'),
            ss.Result('n_started_tr', dtype=int, label='Started Treatment')
        )
        return

    def step(self):
        new_candidates, under_treatment = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        all_treated = newly_treated + len(under_treatment)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            self.treated[receive_uids] = True
        if len(under_treatment):
            self.product.administer(self.sim.people, under_treatment)
        self.results['n_started_tr'][self.sim.ti] = newly_treated
        self.results['n_tested'][self.sim.ti] = all_treated
        return receive_uids

    def get_eligible(self):
        # Only agents currently infected
        infected_uids = self.sim.people.typhoid.infected.uids
        # Those who are under treatment
        under_treatment = self.sim.people.infection_clearence.treated.uids
        # Those who are not under treatment
        untreated = ~self.sim.people.infection_clearence.treated.uids
        # Old patients are those under treatment
        old_patients = infected_uids.intersect(under_treatment)
        # New candidates are infected uids who are not under treatment
        new_candidates = infected_uids.intersect(untreated)
        return new_candidates, old_patients


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Base class for testing interventions.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = ss.FloatArr(prob_t, label='prob_t')    # Probability of being tested
        self.prob_tp = ss.FloatArr(prob_tp, label='prob_tp')  # Probability of testing positive given tested
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested', default=np.nan)
        self.ti_positive = ss.FloatArr('ti_positive', default=np.nan)
        self.define_results(
            ss.Result('new_positive', dtype=int, label="New Positive"),
            ss.Result('new_tested', dtype=int, label="New Tested"),
            ss.Result('positivity', dtype=float, label="Positivity")
        )
        return

    def step(self):
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        # Of those who were tested and are infected
        infected_uids = self.sim.people.typhoid.infected.uids
        are_pos_uids = infected_uids.intersect(tested_uids)
        # Decide whether the test actually comes back positive
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = self.sim.ti
        self.ti_positive[tested_pos_uids] = self.sim.ti
        self.results['new_tested'][self.sim.ti] = len(tested_uids)
        self.results['new_positive'][self.sim.ti] = len(tested_pos_uids)
        # Calculate positivity
        if len(tested_uids) > 0:
            self.results['positivity'][self.sim.ti] = self.results['new_positive'][self.sim.ti] / self.results['new_tested'][self.sim.ti]
        else:
            self.results['positivity'][self.sim.ti] = np.nan
        return tested_uids

    def check_still_positive(self):
        # Reset if no longer infected
        infected_uids = ~self.sim.people.typhoid.infected.uids
        self.positive[infected_uids] = False
        return

    def check_eligibility(self):
        """ Default eligibility, do not test the same person more than once"""
        chronic_uids = self.sim.people.typhoid.chronic.uids.intersect(~self.tested.uids)
        return chronic_uids

    def _eligibility(self):
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(self.sim, **self.eligibility_kwargs)
        elif callable(self.eligibility):
            return self.eligibility(self.sim)
        else:  # Assume self.eligibility is an array of uids
            return self.eligibility


# -- Environmental Interventions
class WASH(ss.Intervention):
    """
    An environmental intervention that targets one of three different
    factors in transmission. Interventions can impact:
     - shedding into the contagion population (affects transmission parameter people -> environment)
     - CFU dose (applied to dose received by each person, or the current CFU level of the environment)
     - and frequency of exposures (lambda in the poisson distribution that produces number of exposures).

    Assumes the intervention is applied over an interval of (continuous) time.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(**kwargs)
        self.start = ss.FloatArr(start_year) if start_year is not None else None
        self.dur = ss.FloatArr(dur) if dur is not None else None
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy of this intervention
        self.efficacy = None              # Current value of efficacy
        self.end = None
        self.time = None
        self.ti = 0  # Time index relative to the start of the intervention
        self.target_baseline = None  # Baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective Value')
        )
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def step(self):
        self.results['effective_value'][self.sim.ti] = self.target_baseline
        if self.sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(self.sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results()
            self.ti += 1
        return

    def _update_results(self):
        self.results['efficacy'][self.sim.ti] = self.efficacy
        self.results['effective_value'][self.sim.ti] = (1.0 - self.efficacy) * self.target_baseline
        return


class SheddingReduction(WASH):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class EnvironmentalExposureReduction(WASH):
    """
    Results in a reduction in frequency of exposure due to interventions such
    as dietary changes, crop irrigation, health inspections of food vendors.
    
    Efficacy for this intervention is a multiplier on # exposures. This means
    that if we want to reduce the n_exposure rate by half throughout the
    simulation, we have to apply the reduction at a single point in time, because
    this intervention modifies the model/module parameter.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class EnvironmentalSeasonality(ss.Intervention):
    """
    Use the mechanism of interventions to increase the number of CFUs in the environment.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # Pattern of seasonal cfu
        self.end_day = None
        self.time = None
        self.ti = 0  # Time index relative to the start of the simulation
        self.define_results(
            ss.Result('seasonal_cfu', dtype=float, label="Seasonal CFUs")
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.end - sim.pars.start
        # This is the "time" vector or variable that will be evaluated
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.define_results(
            ss.Result('seasonal_cfu', dtype=float, label="Seasonal CFUs")
        )
        if self.pattern is None:
            raise ValueError('No seasonal pattern specified')
        return

    def step(self):
        if self.sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            # Update the CFU concentration in the environmental pool
            pool = self.sim.demographics['environmentalpool']
            current_cfu = pool.sv.cfu_conc[self.sim.ti - 1] * pool.pars.volume
            pool.sv.cfu_conc[self.sim.ti - 1] = (current_cfu + seasonal_cfu) / pool.pars.volume
            self.results['seasonal_cfu'][self.sim.ti] = seasonal_cfu
            self.ti += 1
        return


class EnvironmentalTrapezoidalModulation(WASH):
    """
    Results in a reduction of the relative exposure to the environment
    due crop irrigation, health inspections of food vendors.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class EnvironmentalCleanup(WASH):
    """
    Cleans up the environment by reducing CFUs based on efficacy.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class BehavioralChange(WASH):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.
    
    In starsim behavioral changes will be represented by a reduction in each
    agent's relative susceptibility and transmissibility.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            multiplier=0.5
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Clear the infectiousness of individuals by reducing their infectiousness level.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            clearence_rate=0.2  # Fraction of infectiousness CFUs per day that are cleared
        )
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # Estimate how many CFUs are cleared in one timestep
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class VaccinationWithWaning(ss.RoutineDelivery):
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
    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(**kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarr(booster_prob)
        self.dose_interval = dose_interval  # Number of years between 1st dose and booster dose
        self.age_pars = ss.Pars(age_pars) if age_pars is not None else ss.Pars()
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)  # Time (year) of vaccination
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)  # Age at vaccination
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)  # Time until needing the booster
        self.n_doses = ss.FloatArr('n_doses', default=0)
        self.debug = debug
        if self.debug:
            self.results = ss.Results('vaccination_with_waning')
            self.results.define_results(
                ss.Result('immunity', dtype=float, label="Acquired Immunity")
            )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_results(
            ss.Result('immunity', dtype=float, label="Acquired Immunity")
        )
        return

    def step(self):
        # Deliver vaccinations and update immunity
        super().step()
        uids = self.vaccinated.uids
        self.update_acquired_immunity(uids)
        return

    def update_acquired_immunity(self, uids):
        """
        Update the acquired immunity for vaccinated individuals with waning.
        """
        module = self.sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time, in calendar years, when the individual received the vaccine
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        # Update immunity with waning
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(self.sim.t.to('year'), t_vaccinated, fixed_immunity, decay),
            a_min=0.0,
            a_max=1.0
        )
        # Update relative susceptibility based on acquired immunity
        module.rel_sus[uids] = 1.0 - module.immunity_acquired[uids]
        return


# -- Products
class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            efficacy=1.0
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class TyphoidVaccine(ss.Vx):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected).

    Args:
        efficacy (float): efficacy of the vaccine (0<=efficacy<=1)
        leaky (bool): whether the vaccine is leaky or not
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # Apply probability of vaccine taking
            vaccine_takes = ss.bernoulli(p=1.0 - self.pars.efficacy).filter(uids)
            people.typhoid.rel_sus[vaccine_takes] = 0.0
        return
