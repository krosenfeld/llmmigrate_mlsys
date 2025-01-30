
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
__all__  = ['BaseTest']
# Treatments applied to people
__all__ += ['AcuteTreatment', 'InfectionClearance', 'VaccinationWithWaning']
# Interventions applied to the environment or environmental transmission
__all__ += [
    'SheddingReduction', 'EnvironmentalCleanup', 'EnvironmentalExposureReduction',
    'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation'
]
# Interventions that are not treatments but change some of the agents properties
__all__ += ['BehavioralChange']
# Products
__all__ += [
    'InfectiousnessRedux', 'InfectiousnessClearance',
    'BlockingVaccine', 'TyphoidVaccine'
]


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level.

    For instance, Infectiousness is constant throughout the acute duration and is
    determined by TAI (Typhoid Acute Infectiousness). This is mediated by the
    product's treatment multiplier when an individual seeks treatment.
    For an agent who sought and received treatment,
    from treatment day to the end of the stage, its new infectiousness level is
    I(Acute) = TAI * product treatment multiplier

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. New candidates: acute agents who are untreated and would
            seek treatment today
       - b. Previous candidates: acute agents under treatment continue to
            be under treatment until they are no longer acute
    - 1. Of the ones that are eligible to 'seek' treatment today, decide who
         does and who doesn't receive treatment
    - 2. Treat new candidates
    - 3. Count how many people receive treatment today
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.Bernoulli(p=self.prob)
        self.treated = ss.BoolArray(name='treated')
        self.results = ss.ResultStore()
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.results.create_result(name='n_treated', size=sim.npts, dtype=int, label="Number of Treated Individuals")
        self.initialized = True
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: incorporate self.eligibility if provided
        # Only agents experiencing the acute stage of infection
        acute_uids = sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.ti
        seeks_treatment_uids = sim.people.uid[seeks_treatment]
        new_candidates = acute_uids.intersection(seeks_treatment_uids)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "infectiousness_clearance" product, which
    results in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level at every timestep.

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. New candidates: infected agents
       - b. Previous candidates: people under treatment continue to
            be under treatment until they are no longer infected.
    - 1. Treat new candidates AND patients under treatment
    - 2. Count how many people receive treatment today and how many NEW started treatment today
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArray(name='treated')
        self.results = ss.ResultStore()
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.results.create_result(
            name='n_treated',
            size=sim.npts,
            dtype=int,
            label="Number of Individuals Treated Today"
        )
        self.results.create_result(
            name='n_started_tr',
            size=sim.npts,
            dtype=int,
            label="Number of Individuals Starting Treatment Today"
        )
        self.initialized = True
        return

    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = new_patients.union(under_treatment)
        cleared_uids = treated.intersection(sim.people.typhoid.infectiousness < 0)
        if cleared_uids:
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                setattr(sim.people.typhoid.statesdict[state], 'uids', getattr(sim.people.typhoid.statesdict[state], 'uids').difference(cleared_uids))

            # Reset time-related states
            for state in [
                "ti_prepatent", "ti_acute", "ti_seek_trtment",
                "ti_subclinical", "ti_chronic", "ti_dead"
            ]:
                setattr(sim.people.typhoid.statesdict[state], 'uids', np.nan)

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.ti
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.ti + 1
            # Update results after state changes
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: incorporate self.eligibility if provided
        # Only agents experiencing an infection
        infected_uids = sim.people.typhoid.infected.uids

        # Those who are already under treatment
        under_treatment = self.treated.uids

        # New patients are infected agents not already under treatment
        new_patients = infected_uids.difference(under_treatment)

        return new_patients, under_treatment


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t              (float) : probability of eligible people (chronic) being selected to receive a test
         prob_tp             (float) : probability of tested people who are infected receiving a positive diagnosis (true positive)
         eligibility         (array/callable) : indices OR callable that returns eligible indices
         eligibility_kwargs  (dict)  : keyword arguments passed to eligibility() if eligibility is a function/callable
         kwargs              (dict)  : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Probability of a true positive given testing
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.Bernoulli(p=self.prob_t)
        self.test_dist = ss.Bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArray(name='tested', default=False)
        self.positive = ss.BoolArray(name='positive', default=False)
        self.ti_tested = ss.FloatArray(name='ti_tested')
        self.ti_positive = ss.FloatArray(name='ti_positive')
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.results.create_result(
            name='new_positive',
            size=sim.npts,
            dtype=int,
            label="New Positive Tests Today"
        )
        self.results.create_result(
            name='new_tested',
            size=sim.npts,
            dtype=int,
            label="Number of Individuals Tested Today"
        )
        self.results.create_result(
            name='positivity',
            size=sim.npts,
            dtype=float,
            label="Test Positivity Rate Today"
        )

        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        self.initialized = True
        return

    def apply(self, sim):
        self.reset_positives(sim)
        eligible_uids = self.get_eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        
        # Identify which tested individuals are actually infected
        infected_uids = sim.people.typhoid.infected.uids
        are_positive_candidates = tested_uids.intersection(infected_uids)
        tested_positive_uids = self.test_dist.filter(are_positive_candidates)
        
        self.tested[tested_uids] = True
        self.positive[tested_positive_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_positive_uids] = sim.ti
        
        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_positive_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(
            self.results['new_positive'][sim.ti],
            self.results['new_tested'][sim.ti]
        )
        return tested_uids

    def reset_positives(self, sim):
        # Reset positive status if no longer infected
        non_infected_uids = sim.people.typhoid.infected.uids.complement()
        self.positive[non_infected_uids] = False
        return

    def default_eligibility(self, sim):
        """ Default eligibility: chronic carriers not yet tested """
        chronic_uids = sim.people.typhoid.chronic.uids.difference(self.tested.uids)
        return chronic_uids

    def get_eligibility(self, sim):
        """ Determine eligibility based on provided callable or array """
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental Interventions
class WASH(ss.Intervention):
    """
    An environmental intervention that targets one of three different
    factors in transmission. Interventions can impact:
     - Shedding into the contagion population (affects transmission parameter from people to environment)
     - CFU dose (applied to dose received by each person, or the current CFU level of the environment)
     - Frequency of exposures (lambda in the Poisson distribution that produces number of exposures).

    Assumes the intervention is applied over an interval of (continuous) time.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy of this intervention
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0  # Time index relative to the start of the simulation
        self.target_baseline = None  # Baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        return

    def initialize(self, sim):
        # Starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']

        # This is the "time" vector or variable that will be evaluated.
        # time = 0 represents time relative to the start of the temporal pattern.
        self.time = np.arange(0, self.dur, sim.dt)
        self.results.create_result(
            name='efficacy',
            size=sim.npts,
            dtype=float,
            label="Intervention Efficacy"
        )
        self.results.create_result(
            name='effective_value',
            size=sim.npts,
            dtype=float,
            label="Effective Value of Target Parameter"
        )

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if isinstance(self.efficacy_pattern, (int, float)):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        self.initialized = True
        return

    def get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def set_target_value(self, sim, value):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, value)
        return

    def apply(self, sim):
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time) > 0:
            current_time = self.time[0]
            self.efficacy = self.efficacy_pattern(current_time)
            self.time = self.time[1:]
            effective_value = (1.0 - self.efficacy) * self.target_baseline
            self.set_target_value(sim, effective_value)
            self.update_results(sim, effective_value)
            self.ti += 1
        return

    def update_results(self, sim, effective_value):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = effective_value
        return


class SheddingReduction(WASH):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self.get_target_baseline(sim)
        return

    def apply(self, sim):
        super().apply(sim)
        return


class EnvironmentalExposureReduction(WASH):
    """
    Results in a reduction in frequency of exposure due to interventions such
    as dietary changes, crop irrigation, health inspections of food vendors.

    Efficacy for this intervention is a multiplier on # exposures. This means
    that if we want to reduce the n_exposure rate by half throughout the
    simulation, we have to apply the reduction at a single point in time because
    this intervention modifies the model/module parameter.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self.get_target_baseline(sim)
        return

    def apply(self, sim):
        super().apply(sim)
        return


class EnvironmentalTrapezoidalModulation(WASH):
    """
    Results in a modulation of the relative exposure to the environment
    due to crop irrigation, health inspections of food vendors, etc.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self.get_target_baseline(sim)
        return

    def apply(self, sim):
        self.efficacy = 0.0
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time) > 0:
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        effective_value = self.efficacy * self.target_baseline
        self.set_target_value(sim, effective_value)
        self.update_results(sim, effective_value)
        return


class EnvironmentalCleanup(WASH):
    """
    Simulates environmental cleanup interventions affecting CFU concentrations.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time) > 0:
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            cfu_conc = sim.demographics.environmentalpool.sv.cfu_conc[sim.ti - 1]
            reduced_cfu = (1.0 - efficacy) * cfu_conc
            self.set_target_value(sim, reduced_cfu)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class BehavioralChange(WASH):
    """
    Simulates reduction in exposure amount due to behavioral changes
    (e.g., washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.

    In starsim, behavioral changes are represented by a reduction in each
    agent's relative susceptibility and transmissibility.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time) > 0:
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_value = (1.0 - efficacy) * self.target_baseline
            self.set_target_value(sim, effective_value)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


# Environmental Modulation
class EnvironmentalSeasonality(ss.Intervention):
    """
    Modulates the environmental CFU concentration based on seasonal patterns.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # Pattern of seasonal CFU
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.ResultStore()
        return

    def initialize(self, sim):
        # Starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']

        # This is the "time" variable that will be evaluated
        self.time = np.arange(0, self.dur, sim.dt)
        self.results.create_result(
            name='seasonal_cfu',
            size=sim.npts,
            dtype=float,
            label="Seasonal CFUs Added to Environment"
        )
        self.initialized = True
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time) > 0:
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc[sim.ti - 1] * sim.demographics.environmentalpool.pars.volume
            updated_cfu = (current_cfu + seasonal_cfu) / sim.demographics.environmentalpool.pars.volume
            sim.demographics.environmentalpool.sv.cfu_conc[sim.ti - 1] = updated_cfu
            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(multiplier=0.5)
        self.update_parameters(pars)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Clearance of infectiousness over time. This product continuously reduces
    the infectiousness level of treated individuals.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(clearance_rate=0.2)  # Fraction of infectiousness cleared per day
        self.update_parameters(pars)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # Calculate clearance based on the rate and timestep
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance
        return


class VaccinationWithWaning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning immunity.

    Args:
         prob           (float/array) : Probability of eligible population getting vaccinated. Interpreted as an annual probability by default.
         annual_prob    (bool)         : Whether prob represents an annual probability or a per-timestep probability.
         booster_prob   (float)        : Conditional probability of receiving a booster dose given that an individual has received their first dose.
         dose_interval  (float)        : The interval of time in years between an individual receiving their first dose and their booster.
         age_pars       (dict)         : Dictionary with min_age and max_age to determine the eligible age group.
         label          (str)          : Name of the vaccination strategy.
         kwargs         (dict)         : Passed to RoutineDelivery().
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # Number of years between first dose and booster
        self.age_pars = ss.Pars(age_pars) if age_pars else ss.Pars()
        self.coverage_dist = ss.Bernoulli(p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArray(name='vaccinated')
        self.t_vaccinated = ss.FloatArray(name='t_vaccinated', default=np.nan)  # Time (year) of vaccination
        self.a_vaccinated = ss.FloatArray(name='a_vaccinated', default=np.nan)  # Age at vaccination
        self.t_to_booster = ss.FloatArray(name='t_to_booster', default=np.nan)  # Time until booster
        self.n_doses = ss.IntArray(name='n_doses', default=0)
        self.debug = debug
        if self.debug:
            self.results = ss.ResultStore()
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.coverage_dist = ss.Bernoulli(p=self.prob)
        if self.debug:
            self.results.create_result(
                name='immunity',
                shape=(sim.npts, sim.pars["n_agents"]),
                dtype=float,
                label="Acquired Immunity"
            )
        return

    def age_eligibility(self, sim):
        is_eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        """
        Update the acquired immunity for vaccinated individuals. Immunity wanes over time.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time of vaccination
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        immunity = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0,
            a_max=1.0
        )
        module.immunity_acquired[uids] = immunity
        return

    def apply(self, sim):
        """
        Deliver the vaccination by finding who's eligible and apply the vaccine.
        Handle booster doses as necessary.
        """
        if sim.year < self.start_year or sim.year > self.end_year:
            return

        # Update booster timers
        self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt

        # Vaccination probability for the current timestep
        prob = self.prob[sim.ti]
        self.coverage_dist.set(p=prob)

        # Eligibility for first dose
        is_eligible = self.eligibility(sim)
        is_not_vaccinated = ~self.vaccinated
        eligible_for_dose = is_eligible & is_not_vaccinated

        # Select individuals to receive the first dose
        new_dose_uids = self.coverage_dist.filter(eligible_for_dose)
        if len(new_dose_uids):
            self.vaccinated[new_dose_uids] = True
            self.t_vaccinated[new_dose_uids] = sim.year
            self.a_vaccinated[new_dose_uids] = sim.people.age[new_dose_uids]
            self.n_doses[new_dose_uids] = 1
            self.t_to_booster[new_dose_uids] = self.dose_interval

        # Handle booster doses
        if self.booster_prob[self.ti] > 0.0:
            booster_prob = self.booster_prob[self.ti]
            is_eligible_booster = (
                self.vaccinated &
                (self.n_doses == 1) &
                (self.t_to_booster <= 0.0)
            )
            self.coverage_dist.set(p=booster_prob)
            booster_uids = self.coverage_dist.filter(is_eligible_booster)
            if len(booster_uids):
                self.t_vaccinated[booster_uids] = sim.year
                self.a_vaccinated[booster_uids] = sim.people.age[booster_uids]
                self.t_to_booster[booster_uids] = np.inf  # Reset booster timer
                self.n_doses[booster_uids] += 1

        vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)

        # Update relative susceptibility based on acquired immunity
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results["immunity"][sim.ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated.uids


class BlockingVaccine(ss.Product):
    """
    An acquisition-blocking vaccine that impacts the overall probability of infection
    after exposure by modifying the 'susceptibility level' state (typhoid.immunity).
    If the immunity level is 0, then the agent can't acquire an infection.
    If the level is 1.0, it can acquire the infection, also depending on other factors.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(efficacy=1.0)
        self.update_parameters(pars)
        return

    def administer(self, people, uids):
        """ Apply the vaccine to the requested uids by reducing their susceptibility """
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class TyphoidVaccine(ss.Vaccine):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter),
    or not, in which case the efficacy is the probability that the vaccine "takes",
    meaning that person is 100% protected (and the remaining people are 0% protected).

    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): If True, the vaccine is leaky; otherwise, it's all-or-nothing.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(
            efficacy=0.9,
            leaky=True
        )
        self.update_parameters(pars)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Apply all-or-nothing efficacy
            protection = np.random.binomial(1, 1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] *= protection
        return
