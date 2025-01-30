
"""
Define Typhoid-specific treatments and diagnostics (interventions) using starsim (ss) v2.2.0.
This includes interventions (e.g., campaigns that find eligible people) and products.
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
    'SheddingReduction', 'EnvironmentalCleanup', 
    'EnvironmentalExposureReduction',
    'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation'
]
# Interventions that are not treatments but change some of the agents' properties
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

    This intervention uses the "InfectiousnessRedux" product, which reduces
    an agent's infectiousness level, effectively reducing or blocking shedding.

    Mechanics:
    - Identify new and ongoing acute cases eligible for treatment.
    - Apply treatment probabilistically based on coverage.
    - Record the number of treated individuals.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ResultDict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.add_result('n_treated', dtype=int, size=sim.npts, label="Number Treated Today")
        self.initialized = True
    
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
        Retrieve UIDs eligible for treatment:
        - Currently acute and untreated.
        - Seeking treatment at this timestep.
        """
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.ti
        seeks_treatment_uids = sim.people.filter(seeks_treatment).uids
        new_candidates = acute_uids.intersection(seeks_treatment_uids)
        return new_candidates

class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection across all stages.

    Utilizes the "InfectiousnessClearance" product to reduce infectiousness
    over time, eventually clearing the infection.

    Mechanics:
    - Identify new and ongoing infected individuals eligible for clearance.
    - Apply clearance treatment.
    - Update infection states and record treatment counts.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.add_result('n_treated', dtype=int, size=sim.npts, label="Number Treated Today")
        self.results.add_result('n_started_tr', dtype=int, size=sim.npts, label="Started Treatment Today")
        self.initialized = True
    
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

        # Clear infections if infectiousness is below threshold
        treated_uids = new_patients.union(under_treatment)
        cleared_uids = treated_uids.intersection(sim.people.typhoid.infectiousness < 0)
        if cleared_uids:
            sim.people.typhoid.reset_infection(cleared_uids)

    def get_eligible(self, sim):
        """
        Retrieve UIDs eligible for infection clearance:
        - Currently infected.
        - Under or not under treatment.
        """
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = sim.people.infection_clearance.treated.uids
        untreated = infected_uids.difference(under_treatment)
        old_patients = infected_uids.intersection(under_treatment)
        new_patients = infected_uids.intersection(untreated)
        return new_patients, old_patients

# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Diagnostic test to identify chronic typhoid carriers.

    Args:
         prob_t              (float): Probability of eligible individuals being tested.
         prob_tp             (float): Probability of a true positive result.
         eligibility         (array/callable): Eligible UIDs or a function to determine eligibility.
         eligibility_kwargs  (dict): Additional arguments for eligibility function.
         kwargs              (dict): Additional keyword arguments for Intervention base class.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.add_result('new_positive', dtype=int, size=sim.npts, label="New Positive Tests")
        self.results.add_result('new_tested', dtype=int, size=sim.npts, label="New Tests Conducted")
        self.results.add_result('positivity', dtype=float, size=sim.npts, label="Test Positivity Rate")

        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        self.initialized = True
    
    def apply(self, sim):
        self.reset_positive_tests(sim)
        eligible_uids = self.determine_eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = tested_uids.intersection(infected_uids)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(len(tested_pos_uids), len(tested_uids))
    
    def reset_positive_tests(self, sim):
        """Reset positive tests for individuals no longer infected."""
        no_longer_infected = sim.people.typhoid.not_infected.uids
        self.positive[no_longer_infected] = False
    
    def determine_eligibility(self, sim):
        """Determine eligible UIDs based on eligibility criteria."""
        if callable(self.eligibility):
            return self.eligibility(sim, **(self.eligibility_kwargs or {}))
        else:
            return self.eligibility
    
    def default_eligibility(self, sim):
        """Default eligibility: chronic carriers not yet tested."""
        chronic_uids = sim.people.typhoid.chronic.uids
        return chronic_uids.difference(self.tested.uids)

# -- Environmental interventions
class WASH(ss.Intervention):
    """
    Environmental intervention targeting transmission factors such as shedding,
    CFU dose, or exposure frequency.

    Args:
         start_year   (float): Year to start the intervention.
         dur          (float): Duration of the intervention in years.
         efficacy     (Pattern or float): Efficacy pattern or constant.
         kwargs       (dict): Additional keyword arguments for Intervention base class.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.start = self.start or sim.pars.start
        self.dur = self.dur or (sim.pars.end - sim.pars.start)
        self.time = sc.arange(0, self.dur, sim.dt)
        self.results.add_result('efficacy', dtype=float, size=sim.npts, label="Intervention Efficacy")
        self.results.add_result('effective_value', dtype=float, size=sim.npts, label="Effective Parameter Value")

        if self.efficacy_pattern is None:
            raise ValueError('Efficacy pattern or value must be specified.')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        self.initialized = True
    
    def _get_target_baseline(self, sim):
        """Retrieve the baseline value of the target attribute."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_value(self, sim, value):
        """Set the target attribute to a new value."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, value)
    
    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            self.efficacy = self.efficacy_pattern(current_time)
            self.time = self.time[1:]
            effective_value = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_value(sim, effective_value)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = effective_value
            self.ti += 1

class SheddingReduction(WASH):
    """
    Simulates sanitation interventions like latrines and sewage disposal.
    Reduces daily shedding amounts by applying a multiplier.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True

    def apply(self, sim):
        super().apply(sim)

class EnvironmentalExposureReduction(WASH):
    """
    Reduces the frequency of environmental exposures due to interventions
    like dietary changes or health inspections.

    Efficacy is a multiplier on the number of exposures.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True

    def apply(self, sim):
        super().apply(sim)

class EnvironmentalTrapezoidalModulation(WASH):
    """
    Modulates environmental exposure using a trapezoidal pattern,
    affecting relative exposure levels.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            self.efficacy = self.efficacy_pattern(current_time * days_per_year)
            self.time = self.time[1:]
            effective_value = self.efficacy * self.target_baseline
            self._set_target_value(sim, effective_value)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = effective_value
            self.ti += 1

class EnvironmentalCleanup(WASH):
    """
    Cleans up the environment by reducing CFU concentrations.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.initialized = True

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            efficacy = self.efficacy_pattern(current_time)
            self.time = self.time[1:]
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc[sim.ti-1]
            reduced_cfu = (1.0 - efficacy) * current_cfu
            sim.demographics.environmentalpool.sv.cfu_conc[sim.ti-1] = reduced_cfu
            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1

class BehavioralChange(WASH):
    """
    Simulates behavioral changes that reduce exposure dose, such as handwashing.
    Reduces agents' relative susceptibility and transmissibility.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True

    def apply(self, sim):
        super().apply(sim)
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy
            effective_value = (1.0 - efficacy) * self.target_baseline
            self._set_target_value(sim, effective_value)
            sim.diseases.typhoid.rel_sus = effective_value
            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1

# Environmental modulation
class EnvironmentalSeasonality(ss.Intervention):
    """
    Introduces seasonal variation in environmental CFUs based on a seasonal pattern.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti = 0
        self.results = ss.ResultDict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.start = self.start or sim.pars.start
        self.dur = self.dur or (sim.pars.end - sim.pars.start)
        self.time = sc.arange(0, self.dur, sim.dt)
        self.results.add_result('seasonal_cfu', dtype=float, size=len(self.time), label="Seasonal CFUs")
        self.initialized = True
    
    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc[sim.ti-1]
            new_cfu = (current_cfu * sim.demographics.environmentalpool.pars.volume + seasonal_cfu) / sim.demographics.environmentalpool.pars.volume
            sim.demographics.environmentalpool.sv.cfu_conc[sim.ti-1] = new_cfu
            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1

# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduces infectiousness of individuals, applied to acute cases.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(multiplier=0.5)
        self.update_parameters(pars)
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier

class InfectiousnessClearance(ss.Product):
    """
    Gradually clears infectiousness from individuals over time.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(clearance_rate=0.2)  # Fraction of infectiousness cleared per day
        self.update_parameters(pars)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
    
    def administer(self, sim, uids):
        # Calculate clearance for the current timestep
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance
        sim.people.typhoid.infectiousness[uids] = np.clip(sim.people.typhoid.infectiousness[uids], a_min=0.0, a_max=None)

class VaccinationWithWaning(ss.RoutineDelivery):
    """
    Handles vaccination with waning immunity over time.

    Args:
         prob           (float/array): Probability of eligible population getting vaccinated each timestep.
         booster_prob   (float): Probability of receiving a booster dose.
         dose_interval  (float): Time in years between first dose and booster.
         age_pars       (dict): Age range for eligibility.
         label          (str): Label for the vaccination strategy.
         kwargs         (dict): Additional keyword arguments for RoutineDelivery base class.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars) if age_pars else ss.Pars(min_age=0, max_age=np.inf)
        self.coverage_dist = ss.bernoulli(p=0.0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses', default=0)
        self.debug = debug
        if self.debug:
            self.results = ss.ResultDict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.booster_prob = np.full_like(self.booster_prob, self.booster_prob, dtype=float)
        if self.debug:
            self.results.add_result('immunity', dtype=float, shape=(sim.npts, sim.pars.n_agents), label="Acquired Immunity")
        self.initialized = True
    
    def age_eligibility(self, sim):
        """Determine eligibility based on age."""
        eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return eligible
    
    def update_acquired_immunity(self, sim, uids):
        """
        Update immunity based on vaccination and waning over time.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        immunity_gain = max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay)
        sim.diseases.typhoid.immunity_acquired[uids] = np.clip(immunity_gain, 0.0, 1.0)
    
    def apply(self, sim):
        """Deliver vaccinations and handle booster doses."""
        if sim.year < self.start_year or sim.year > self.end_year:
            return
        
        # Update booster timers
        self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt

        # Vaccinate eligible individuals
        is_eligible_first_dose = self.check_eligibility(sim) & ~self.vaccinated
        self.coverage_dist.set(p=self.prob)
        new_vaccinations = self.coverage_dist.filter(is_eligible_first_dose)
        if new_vaccinations:
            self.vaccinated[new_vaccinations] = True
            self.t_vaccinated[new_vaccinations] = sim.year
            self.a_vaccinated[new_vaccinations] = sim.people.age[new_vaccinations]
            self.n_doses[new_vaccinations] = 1
            self.t_to_booster[new_vaccinations] = self.dose_interval

        # Handle booster vaccinations
        is_eligible_booster = (
            self.vaccinated & 
            (self.n_doses == 1) & 
            (self.t_to_booster <= 0.0)
        )
        booster_prob = self.booster_prob[self.ti] if self.ti < len(self.booster_prob) else self.booster_prob[-1]
        if booster_prob > 0.0:
            self.coverage_dist.set(p=booster_prob)
            new_boosters = self.coverage_dist.filter(is_eligible_booster)
            if new_boosters:
                self.t_vaccinated[new_boosters] = sim.year
                self.a_vaccinated[new_boosters] = sim.people.age[new_boosters]
                self.t_to_booster[new_boosters] = np.inf
                self.n_doses[new_boosters] += 1

        # Update immunity for all vaccinated individuals
        vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results["immunity"][self.ti, :] = sim.diseases.typhoid.immunity_acquired[:]

class BlockingVaccine(ss.Product):
    """
    Acquisition Blocking vaccine that reduces the probability of infection 
    by modifying the susceptibility level of individuals.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(efficacy=1.0)
        self.update_parameters(pars)
    
    def administer(self, people, uids):
        """Reduce susceptibility based on vaccine efficacy."""
        reduction = self.pars.efficacy * people.typhoid.immunity[uids]
        people.typhoid.susceptibility[uids] = np.maximum(0.0, people.typhoid.susceptibility[uids] - reduction)

class TyphoidVaccine(ss.Vaccine):
    """
    Vaccine affecting the probability of Typhoid infection.

    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): If True, applies a uniform protection level. If False, applies probabilistic protection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(efficacy=0.9, leaky=True)
        self.update_parameters(pars)
    
    def administer(self, people, uids):
        """Apply vaccine effect based on leaky or all-or-nothing models."""
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            protection = np.random.binomial(1, 1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] *= protection

# -- Additional Utility Classes and Methods (if needed)
# Assuming that reset_infection is a method in the Typhoid model to clear infection states
def reset_infection(self, uids):
    """Reset infection states for specified UIDs."""
    states = ["prepatent", "acute", "subclinical", "chronic"]
    for state in states:
        setattr(self, state, getattr(self, state) & ~uids)
    self.infectiousness[uids] = 0.0
    self.recovered[uids] = True
    self.ti_recovered[uids] = sim.ti
    self.ti_susceptible[uids] = sim.ti + 1
    self.update_results()

# Attach the reset_infection method to the Typhoid model
typhoidsim.TyphoidModel.reset_infection = reset_infection
