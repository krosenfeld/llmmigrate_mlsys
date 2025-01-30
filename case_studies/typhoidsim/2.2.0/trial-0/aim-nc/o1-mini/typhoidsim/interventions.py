
"""
Refactored Typhoid-specific treatments and diagnostics (interventions) for starsim (ss) v2.2.0.
This includes interventions (e.g., campaigns that find eligible people) and products.
Maintains the same style, functionality, and structure as the original code.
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
__all__ += ['acute_treatment', 'infection_clearance', 'vaccination_with_waning']
# Interventions applied to the environment or environmental transmission
__all__ += ['shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
            'environmental_seasonality', 'environmental_trapezoidal_modulation']
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['behavioral_change']
# Products
__all__ += ['infectiousness_reduction', 'infectiousness_clearance', 'blocking_vaccine',
            'typhoid_vaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    Uses the "infectiousness_reduction" product, resulting in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level.

    For example, Infectiousness is constant throughout the acute duration and is determined by Typhoid Acute 
    Infectiousness (TAI). This is mediated by the product's treatment multiplier when an individual seeks treatment.
    For an agent who sought and received treatment, from treatment day to the end of the stage, its new infectiousness
    level is I(Acute) = TAI * product treatment multiplier

    Basic mechanics:
    1. Find candidate agents:
       a. New candidates: acute agents who are untreated and would seek treatment today
       b. Previous candidates: acute agents under treatment continue to be under treatment until they are no longer acute
    2. Decide who among eligible candidates receives treatment today
    3. Treat new candidates
    4. Count the number of people treated today
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.distributions.Bernoulli(p=self.prob)
        self.treated = ss.BooleanArray('treated')
        self.results = ss.ResultStore()
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.results.add_result('n_treated', sim.npts, dtype=int, label="Number of treated individuals today")
        self.initialized = True
    
    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.sample(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated > 0:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.timestep] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. Includes new and ongoing treatments.
        """
        # TODO: Integrate self.eligibility conditions
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.timestep
        new_candidates = acute_uids.intersection(seeks_treatment)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, affecting all infection types (prepatent, acute, subclinical, chronic).

    Uses the "infectiousness_clearance" product to reduce or block shedding by decreasing the agent's infectiousness level
    at each timestep.

    Basic mechanics:
    1. Find candidate agents:
       a. New candidates: infected agents
       b. Previous candidates: individuals under treatment continue until they are no longer infected
    2. Treat new candidates and those already under treatment
    3. Count the number of people treated today and how many started treatment today
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BooleanArray('treated')
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.results.add_result('n_treated', sim.npts, dtype=int, label="Number of treated individuals today")
        self.results.add_result('n_started_tr', sim.npts, dtype=int, label="Number of new treatments started today")
        self.initialized = True
    
    def apply(self, sim):
        new_patients, ongoing_treatments = self.get_eligible(sim)
        newly_treated = len(new_patients)
        total_treated = newly_treated + len(ongoing_treatments)

        if newly_treated > 0:
            self.product.administer(sim.people, new_patients)
            self.treated[new_patients] = True

        if len(ongoing_treatments) > 0:
            self.product.administer(sim.people, ongoing_treatments)

        self.results['n_started_tr'][sim.timestep] = newly_treated
        self.results['n_treated'][sim.timestep] = total_treated

        # Reset infectiousness if cleared
        treated = new_patients.union(ongoing_treatments)
        cleared_uids = treated.intersection(sim.people.typhoid.infectiousness < 0)
        if len(cleared_uids) > 0:
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state_time in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state_time][cleared_uids] = np.nan
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.timestep
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.timestep + 1
            sim.people.typhoid.update_results()

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep, including new and ongoing treatments.
        """
        # TODO: Integrate self.eligibility conditions
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = sim.people.infection_clearance.treated.uids
        untreated = ~sim.people.infection_clearance.treated

        ongoing_treatments = infected_uids.intersection(under_treatment)
        new_patients = infected_uids.intersection(~under_treatment)
        return new_patients, ongoing_treatments


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Diagnoses chronic typhoid carriers by testing eligible individuals.

    Args:
         prob_t              (float)       : Probability of eligible people (chronic) being selected to receive a test
         prob_tp             (float)       : Probability of tested infected individuals receiving a positive diagnosis (true positive)
         eligibility         (array/callable): Indices or callable that returns eligible indices
         eligibility_kwargs  (dict)        : Keyword arguments passed to eligibility callable, if applicable
         kwargs              (dict)        : Additional keyword arguments passed to Intervention
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.distributions.Bernoulli(p=self.prob_t)
        self.test_dist = ss.distributions.Bernoulli(p=self.prob_tp)
        self.tested = ss.BooleanArray('tested', default=False)
        self.positive = ss.BooleanArray('positive', default=False)
        self.ti_tested = ss.FloatArray('ti_tested')
        self.ti_positive = ss.FloatArray('ti_positive')
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.results.add_result('new_positive', sim.npts, dtype=int, label="New positive tests today")
        self.results.add_result('new_tested', sim.npts, dtype=int, label="Number tested today")
        self.results.add_result('positivity', sim.npts, dtype=float, label="Test positivity rate")
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        self.initialized = True
    
    def apply(self, sim):
        self.reset_positive_status(sim)
        eligible_uids = self.determine_eligibility(sim)
        self.coverage_dist.update(p=self.prob_t)
        tested_uids = self.coverage_dist.sample(eligible_uids)
        
        infected_uids = sim.people.typhoid.infected.uids
        are_positive_uids = infected_uids.intersection(tested_uids)
        tested_positive_uids = self.test_dist.sample(are_positive_uids)
        
        self.tested[tested_uids] = True
        self.positive[tested_positive_uids] = True
        self.ti_tested[tested_uids] = sim.timestep
        self.ti_positive[tested_positive_uids] = sim.timestep
        
        self.results['new_tested'][sim.timestep] = len(tested_uids)
        self.results['new_positive'][sim.timestep] = len(tested_positive_uids)
        self.results['positivity'][sim.timestep] = (
            sc.safe_divide(self.results['new_positive'][sim.timestep],
                          self.results['new_tested'][sim.timestep])
        )
        return tested_uids

    def reset_positive_status(self, sim):
        """Reset positive status for individuals no longer infected."""
        no_longer_infected = ~sim.people.typhoid.infected.uids
        self.positive[no_longer_infected] = False

    def default_eligibility(self, sim):
        """Default eligibility: test chronic carriers who haven't been tested yet."""
        chronic_uids = sim.people.typhoid.chronic.uids.intersection(~self.tested.uids)
        return chronic_uids

    def determine_eligibility(self, sim):
        """Determine eligibility based on user-defined criteria."""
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
    Environmental intervention targeting factors in transmission, such as shedding, CFU dose, or exposure frequency.

    Args:
        start_year         (float) : Year to start the intervention
        duration           (float) : Duration in years
        efficacy_pattern   (Pattern) : Temporal pattern of intervention efficacy
        kwargs             (dict)  : Additional keyword arguments passed to Intervention
    """
    
    def __init__(self, start_year=None, duration=None, efficacy_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.start_year = start_year
        self.duration = duration
        self.efficacy_pattern = efficacy_pattern
        self.efficacy = 0.0
        self.end_year = None
        self.time_steps = []
        self.timestep_relative = 0
        self.target_baseline = None
        self.target_attr_path = []
        self.target_attr = None
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.start_year = self.start_year or sim.parameters.get('start', 0)
        self.duration = self.duration or (sim.parameters.get('end', 100) - self.start_year)
        self.time_steps = sc.arange(start=0, stop=self.duration, step=sim.dt)
        self.results.add_result('efficacy', len(self.time_steps), dtype=float, label="Intervention efficacy over time")
        self.results.add_result('effective_value', len(self.time_steps), dtype=float, label="Effective parameter value over time")
        
        if isinstance(self.efficacy_pattern, (int, float)):
            self.efficacy_pattern = Pattern("efficacy", params={'efficacy': self.efficacy_pattern})
        elif not isinstance(self.efficacy_pattern, Pattern):
            raise ValueError('Efficacy pattern must be a number or a Pattern instance.')
    
    def set_target_attribute(self, sim):
        """Retrieve the target attribute based on the attribute path."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        self.target_attr = self.target_attr_path[-1]
        self.target_baseline = getattr(attr, self.target_attr)
    
    def apply(self, sim):
        self.results['effective_value'][self.timestep_relative] = self.target_baseline
        if sim.year >= self.start_year and self.timestep_relative < len(self.time_steps):
            current_time = self.time_steps[self.timestep_relative]
            self.efficacy = self.efficacy_pattern(current_time)
            new_value = (1.0 - self.efficacy) * self.target_baseline
            self.set_attribute_value(sim, new_value)
            self.results['efficacy'][self.timestep_relative] = self.efficacy
            self.results['effective_value'][self.timestep_relative] = new_value
            self.timestep_relative += 1

    def set_attribute_value(self, sim, value):
        """Set the target attribute to a new value."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr, value)


class SheddingReduction(WASH):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy is a multiplier on daily shedding amounts.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.set_target_attribute(sim)
    
    def apply(self, sim):
        super().apply(sim)


class EnvironmentalExposureReduction(WASH):
    """
    Reduces frequency of environmental exposure due to interventions like dietary changes or crop irrigation.
    Efficacy is a multiplier on the number of exposures.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.set_target_attribute(sim)
    
    def apply(self, sim):
        super().apply(sim)


class EnvironmentalTrapezoidalModulation(WASH):
    """
    Modulates environmental exposure using a trapezoidal pattern due to factors like crop irrigation.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.set_target_attribute(sim)
    
    def apply(self, sim):
        if sim.year >= self.start_year and self.timestep_relative < len(self.time_steps):
            current_time = self.time_steps[self.timestep_relative]
            self.efficacy = self.efficacy_pattern(current_time)
            new_value = self.efficacy * self.target_baseline
            self.set_attribute_value(sim, new_value)
            self.results['efficacy'][self.timestep_relative] = self.efficacy
            self.results['effective_value'][self.timestep_relative] = new_value
            self.timestep_relative += 1


class EnvironmentalCleanup(WASH):
    """
    Cleans the environment by reducing CFU concentrations.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.set_target_attribute(sim)
    
    def apply(self, sim):
        if sim.year >= self.start_year and self.timestep_relative < len(self.time_steps):
            efficacy = self.efficacy_pattern(self.time_steps[self.timestep_relative])
            reduced_value = (1.0 - efficacy) * self.target_baseline
            self.set_attribute_value(sim, reduced_value)
            self.results['efficacy'][self.timestep_relative] = efficacy
            self.results['effective_value'][self.timestep_relative] = reduced_value
            self.timestep_relative += 1


class BehavioralChange(WASH):
    """
    Simulates behavioral changes reducing exposure dose, such as handwashing.
    Efficacy is a multiplier on the dose.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.set_target_attribute(sim)
    
    def apply(self, sim):
        super().apply(sim)


# Environmental modulation
class EnvironmentalSeasonality(ss.Intervention):
    """
    Modulates environmental factors seasonally by adjusting CFU concentrations.

    Args:
        start_year          (float) : Year to start the seasonality
        duration            (float) : Duration in years
        seasonal_pattern    (Pattern): Seasonal CFU pattern
        kwargs              (dict)  : Additional keyword arguments passed to Intervention
    """

    def __init__(self, start_year=None, duration=None, seasonal_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.start_year = start_year
        self.duration = duration
        self.seasonal_pattern = seasonal_pattern
        self.time_steps = []
        self.timestep_relative = 0
        self.results = ss.ResultStore()
    
    def initialize_before_simulation(self, sim):
        if self.start_year is None:
            self.start_year = sim.parameters.get('start', 0)
        if self.duration is None:
            self.duration = sim.parameters.get('end', 100) - self.start_year
        self.time_steps = sc.arange(start=0, stop=self.duration, step=sim.dt)
        self.results.add_result('seasonal_cfu', len(self.time_steps), dtype=float, label="Seasonal CFUs added to environment")
        self.initialized = True
    
    def apply(self, sim):
        if sim.year >= self.start_year and self.timestep_relative < len(self.time_steps):
            seasonal_cfu = self.seasonal_pattern(self.time_steps[self.timestep_relative])
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc[self.timestep_relative - 1]
            total_volume = sim.demographics.environmentalpool.pars.volume
            updated_cfu = (current_cfu * total_volume + seasonal_cfu) / total_volume
            sim.demographics.environmentalpool.sv.cfu_conc[self.timestep_relative - 1] = updated_cfu
            self.results['seasonal_cfu'][self.timestep_relative] = seasonal_cfu
            self.timestep_relative += 1


# -- Products
class InfectiousnessReduction(ss.Product):
    """
    Reduction in infectiousness for acute cases, reducing or blocking shedding.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.default_parameters = {'multiplier': 0.5}
        self.parameters.update(pars or {})
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.parameters['multiplier']


class InfectiousnessClearance(ss.Product):
    """
    Gradually reduces infectiousness over time, clearing the infection.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.default_parameters = {'clearance_rate': 0.2}  # Fraction of infectiousness cleared per day
        self.parameters.update(pars or {})
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        self.initialized = True
    
    def administer(self, sim, uids):
        # Calculate clearance based on time step
        clearance_amount = sim.people.typhoid.infectiousness[uids] * (
            self.parameters['clearance_rate'] / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance_amount


class VaccinationWithWaning(ss.RoutineDelivery):
    """
    Vaccination intervention handling waning immunity over time.

    Args:
         prob           (float/array) : Probability of eligible population getting vaccinated annually
         annual_prob    (bool)        : Whether prob represents an annual probability or per-timestep probability
         booster_prob   (float)        : Probability of receiving a booster dose after the initial dose
         dose_interval  (float)        : Interval in years between the first dose and the booster
         age_pars       (dict)         : Dictionary with 'min_age' and 'max_age' to determine eligible age group
         label          (str)          : Name of the vaccination strategy
         debug          (bool)         : If True, stores additional debug information
         kwargs         (dict)         : Additional keyword arguments passed to RoutineDelivery
    """

    def __init__(self, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(**kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = sc.Obj(**(age_pars or {}))
        self.coverage_dist = ss.distributions.Bernoulli(p=0.0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BooleanArray('vaccinated')
        self.t_vaccinated = ss.FloatArray('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArray('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArray('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArray('n_doses', default=0.0)
        self.debug = debug
        if self.debug:
            self.results = ss.ResultStore()
    
    def initialize_before_simulation(self, sim):
        super().initialize_before_simulation(sim)
        if self.debug:
            self.results.add_result('immunity', shape=(sim.npts, sim.population_size), dtype=float, label="Acquired Immunity")
        self.initialized = True
    
    def age_eligibility(self, sim):
        """Determine eligibility based on age parameters."""
        is_eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return is_eligible
    
    def update_acquired_immunity(self, sim, uids):
        """
        Update acquired immunity based on vaccination and waning over time.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        immunity = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        module.immunity_acquired[uids] = immunity
    
    def apply(self, sim):
        """
        Deliver vaccines to eligible individuals and manage booster doses.
        """
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
            ti = sc.findinds(self.timepoints, sim.timestep)[0]
            prob = self.prob[ti]
            is_eligible = self.eligibility(sim)
            is_eligible_not_vax = is_eligible & ~self.vaccinated
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.sample(is_eligible_not_vax)
            if len(new_accept_uids) > 0:
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval
            
            # Handle booster doses
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                is_eligible_booster = (
                    self.vaccinated & 
                    (self.n_doses == 1) & 
                    (self.t_to_booster <= 0.0)
                )
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.sample(is_eligible_booster)
                if len(new_booster_uids) > 0:
                    self.t_vaccinated[new_booster_uids] = sim.year
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf
                    self.n_doses[new_booster_uids] += 1
        
        vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]
        
        if self.debug:
            self.results['immunity'][self.timestep_relative, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated.uids


class BlockingVaccine(ss.Product):
    """
    Acquisition-blocking vaccine that modifies the overall probability of infection upon exposure by adjusting susceptibility.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.default_parameters = {'efficacy': 1.0}
        self.parameters.update(pars or {})
    
    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.parameters['efficacy'] * people.typhoid.immunity[uids]


class TyphoidVaccine(ss.VaccineProduct):
    """
    Vaccine product affecting the probability of typhoid infection.

    Args:
        efficacy (float): Vaccine efficacy (0 <= efficacy <= 1)
        leaky (bool): If True, the vaccine provides partial protection in a leaky manner; if False, it provides all-or-nothing protection
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.default_parameters = {'efficacy': 0.9, 'leaky': True}
        self.parameters.update(pars or {})
    
    def administer(self, people, uids):
        if self.parameters['leaky']:
            people.typhoid.rel_sus[uids] *= (1 - self.parameters['efficacy'])
        else:
            protection = np.random.binomial(1, 1 - self.parameters['efficacy'], size=len(uids))
            people.typhoid.rel_sus[uids] *= protection
