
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
__all__ += ['SheddingReduction', 'EnvironmentalCleanup', 'EnvironmentalExposureReduction',
            'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation']
# Interventions that are not treatments but change some of the agents properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "InfectiousnessRedux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    The basic mechanics of this treatment are:
    0. Find candidate agents:
        a. new candidates: acute agents who are untreated and would
            seek treatment today
    1. Of the ones that are eligible to 'seek' treatment today, decide who
        does and who doesn't receive treatment
    2. Treat new candidates
    3. Count how many people receive treatment today
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility if eligibility is not None else self.default_eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated', label='Treated')
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated')
        )
        return

    def _parse_product(self, product):
        if product is None:
            raise ValueError("AcuteTreatment requires a product (e.g., 'InfectiousnessRedux')")
        self.product = product
        return

    def default_eligibility(self, sim):
        """
        Default eligibility function:
        - Acute agents who are not yet treated and would seek treatment today.
        """
        acute_uids = sim.people.typhoid.acute.uids
        untreated_uids = ~self.treated.uids
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.t.now('year')  # Adjust based on starsim's time handling
        new_candidates = acute_uids.intersect(seeks_treatment & untreated_uids)
        return new_candidates

    def step(self):
        """
        Perform a simulation step:
        - Identify eligible agents
        - Determine who receives treatment based on probability
        - Apply the infectiousness reduction
        - Update treatment records
        - Record the number treated
        """
        sim = self.sim
        eligible_uids = self.eligibility(sim)
        self.coverage_dist.set(p=self.prob)
        receive_uids = self.coverage_dist.filter(eligible_uids)
        if len(receive_uids):
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.ti] = len(receive_uids)
        return


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "InfectiousnessClearance" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level at every timestep.

    The basic mechanics of this treatment are:
    0. Find candidate agents:
        a. new candidates: infected agents
    1. Treat new candidates and existing candidates under treatment
    2. Count how many people start treatment today and treated today
    3. Reset infectiousness for those cleared of infection
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility if eligibility is not None else self.default_eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated', label='Treated')
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated'),        # Includes new and existing
            ss.Result('n_started_tr', dtype=int, label='Started treatment')  # Only new
        )
        return

    def _parse_product(self, product):
        if product is None:
            raise ValueError("InfectionClearance requires a product (e.g., 'InfectiousnessClearance')")
        self.product = product
        return

    def default_eligibility(self, sim):
        """
        Default eligibility function:
        - All infected agents who are either untreated or already under treatment.
        """
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids
        untreated_uids = ~self.treated.uids
        new_patients = infected_uids.intersect(untreated_uids)
        old_patients = infected_uids.intersect(under_treatment)
        return new_patients, old_patients

    def step(self):
        """
        Perform a simulation step:
        - Identify eligible agents (new and existing under treatment)
        - Apply treatment based on probability
        - Update treatment records
        - Record the number treated and started treatment
        - Reset infectiousness for agents cleared of infection
        """
        sim = self.sim
        new_patients, old_patients = self.eligibility(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if len(new_patients):
            self.product.administer(sim.people, new_patients)
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(sim.people, old_patients)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Reset infectiousness for cleared agents
        treated = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated.intersect(sim.people.typhoid.infectiousness < 0)  # Assuming '__lt__' is overridden
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                setattr(sim.people.typhoid.statesdict[state], 'uids', False, subset=cleared_uids)

            # Reset times
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                          "ti_subclinical", "ti_chronic", "ti_dead"]:
                setattr(sim.people.typhoid.statesdict[state], 'uids', np.nan, subset=cleared_uids)

            # Set recovered state and when susceptible
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.t.now('year')  # Adjust based on starsim's time handling
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.t.now('year') + 1  # Assuming step is per year
            sim.people.typhoid.update_results()
        return


class VaccinationWithWaning(ss.Intervention):
    """
    Handle vaccination with waning immunity over time.

    Args:
         prob           (float/arr) : probability of eligible population getting vaccinated, by default interpreted as an annual probability
         annual_prob    (bool)      : whether prob represents an annual probability or a per-time-step probability
         booster_prob   (float)     : conditional probability of receiving a booster dose given that an individual has received their first dose
         dose_interval  (float)     : the interval of time in years between an individual receiving their first dose and their booster
         age_pars       (dict)      : a dictionary with min_age and max_age to determine the age group who is eligible
         label          (str)       : the name of vaccination strategy
         kwargs         (dict)      : passed to Intervention()
    """
    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # Number of years between 1st dose and booster
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated', label='Vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', label='Time Vaccinated', default=np.nan)  # Time of vaccination
        self.a_vaccinated = ss.FloatArr('a_vaccinated', label='Age at Vaccination', default=np.nan)  # Age at vaccination
        self.t_to_booster = ss.FloatArr('t_to_booster', label='Time to Booster', default=np.nan)  # Time until booster needed
        self.n_doses = ss.FloatArr('n_doses', label='Number of Doses', default=0)
        if self.debug:
            self.results += ss.Result('immunity', dtype=float, label='Acquired Immunity', shape=self.sim.pars.n_agents)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('immunity', dtype=float, shape=sim.pars.npts, label='Acquired Immunity')
        self.initialized = True
        return

    def age_eligibility(self, sim):
        """
        Eligibility based on age parameters.
        """
        is_eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        """
        Update the acquired immunity for vaccinated individuals, considering waning.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time of vaccination
        a_vaccinated = self.a_vaccinated[uids]  # Age at vaccination
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Vaccinate eligible individuals based on probability
        - Update vaccination records
        - Handle booster vaccinations
        - Update acquired immunity
        """
        sim = self.sim

        # Vaccinate new candidates
        eligible_uids = self.eligibility(sim)
        self.coverage_dist.set(p=self.prob)
        new_accept_uids = self.coverage_dist.filter(eligible_uids)
        if len(new_accept_uids):
            self.vaccinated[new_accept_uids] = True
            self.t_vaccinated[new_accept_uids] = sim.t.now('year')
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids] = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval   # Set timer for booster

        # Handle booster vaccinations
        if self.booster_prob.size > 0:
            booster_prob = self.booster_prob[self.ti]
            if booster_prob > 0.0:
                is_eligible_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                booster_accept_dist = ss.bernoulli(p=booster_prob)
                new_booster_uids = booster_accept_dist.filter(is_eligible_booster)
                if len(new_booster_uids):
                    self.product.administer(sim.people, new_booster_uids)
                    self.t_vaccinated[new_booster_uids] = sim.t.now('year')
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf  # Reset timer after booster
                    self.n_doses[new_booster_uids] += 1

        # Update acquired immunity
        vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)

        # Record immunity levels if debugging
        if self.debug:
            self.results['immunity'][self.ti, :] = sim.diseases.typhoid.immunity_acquired[:]

        return


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Base class for diagnostic interventions.

    Provides a framework for identifying and testing eligible individuals.
    Subclasses should implement specific diagnostic behaviors.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Probability of testing positive given infection
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', label='Tested', default=False)
        self.positive = ss.BoolArr('positive', label='Positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested', label='Time Tested', default=np.nan)
        self.ti_positive = ss.FloatArr('ti_positive', label='Time Positive', default=np.nan)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_results(
            ss.Result('new_positive', dtype=int, label='New Positive'),
            ss.Result('new_tested', dtype=int, label='New Tested'),
            ss.Result('positivity', dtype=float, label='Positivity')
        )
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def apply(self, sim):
        """
        This method is retained for compatibility but should ideally call 'step()'.
        """
        return self.step()

    def step(self):
        """
        Perform a simulation step:
        - Identify eligible individuals for testing
        - Determine who gets tested based on probability
        - Determine who tests positive based on test sensitivity
        - Update testing records and results
        """
        sim = self.sim

        # Reset positive status for those no longer infected
        self.check_still_positive(sim)

        # Identify eligible individuals
        eligible_uids = self._eligibility(sim)

        # Determine who gets tested
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Determine who tests positive
        infected_uids = sim.people.typhoid.infected.uids
        are_positive_uids = infected_uids.intersect(tested_uids)
        tested_positive_uids = self.test_dist.filter(are_positive_uids)

        # Update testing records
        self.tested[tested_uids] = True
        self.positive[tested_positive_uids] = True
        self.ti_tested[tested_uids] = sim.t.now('year')  # Adjust based on starsim's time handling
        self.ti_positive[tested_positive_uids] = sim.t.now('year')

        # Record results
        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_positive_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(
            self.results['new_positive'][sim.ti], self.results['new_tested'][sim.ti]
        )
        return tested_uids

    def check_still_positive(self, sim):
        """
        Reset positive status for individuals no longer infected.
        """
        cleared_uids = (~sim.people.typhoid.infected).uids
        self.positive[cleared_uids] = False
        return

    def default_eligibility(self, sim):
        """
        Default eligibility function:
        - Chronic agents who have not yet been tested.
        """
        chronic_uids = sim.people.typhoid.chronic.uids
        not_tested_uids = ~self.tested.uids
        eligible_uids = chronic_uids.intersect(not_tested_uids)
        return eligible_uids


# -- Environmental interventions
class SheddingReduction(ss.Intervention):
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
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective Shedding Rate')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply efficacy multiplier to shedding rate
        - Record efficacy and effective shedding rate
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_shedding = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_shedding)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_value'][sim.ti] = effective_shedding
            self.ti += 1
        return


class EnvironmentalCleanup(ss.Intervention):
    """ 
    An intervention that cleans up the environment, reducing CFU concentrations.
    
    Efficacy is a multiplier applied to the current CFU concentration.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective CFU Concentration')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply efficacy multiplier to CFU concentration
        - Record efficacy and effective CFU concentration
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_cfu = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_cfu)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_value'][sim.ti] = effective_cfu
            self.ti += 1
        return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduces the frequency of environmental exposures due to interventions such as
    dietary changes, crop irrigation, and inspections of food vendors.

    Efficacy is a multiplier on the exposure rate (lambda in Poisson distribution).
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Efficacy'),
            ss.Result('effective_lam', dtype=float, label='Effective Exposure Rate')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply efficacy multiplier to exposure rate
        - Record efficacy and effective exposure rate
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_lam = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_lam)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_lam'][sim.ti] = effective_lam
            self.ti += 1
        return


class EnvironmentalSeasonality(ss.Intervention):
    """
    Applies seasonal patterns to environmental factors affecting transmission.

    Efficacy varies based on seasonal patterns (e.g., increased rainfalls may wash away CFUs).
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'seasonality', 'effect']
        self.target_baseline = self._get_target_baseline(sim)
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Seasonal Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective Seasonal Effect')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply seasonal efficacy to environmental transmission factors
        - Record efficacy and effective seasonal effect
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_effect = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_effect)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_value'][sim.ti] = effective_effect
            self.ti += 1
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Applies a trapezoidal modulation pattern to environmental transmission factors,
    allowing for gradual increases and decreases in efficacy.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Trapezoidal Efficacy'),
            ss.Result('effective_rel_trans', dtype=float, label='Effective Relative Transmission')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply trapezoidal efficacy multiplier to relative transmission
        - Record efficacy and effective relative transmission
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_rel_trans = efficacy * self.target_baseline
            self._set_target_val_par(sim, effective_rel_trans)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_rel_trans'][sim.ti] = effective_rel_trans
            self.ti += 1
        return


class BehavioralChange(ss.Intervention):
    """
    Simulates behavioral changes such as washing vegetables or handwashing,
    resulting in reductions in susceptibility and transmissibility.

    Efficacy is a multiplier on both relative susceptibility and relative transmissibility.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        self.define_results(
            ss.Result('efficacy', dtype=float, label='Behavioral Change Efficacy'),
            ss.Result('effective_rel_sus', dtype=float, label='Effective Relative Susceptibility')
        )
        return

    def step(self):
        """
        Perform a simulation step:
        - Apply efficacy multiplier to relative susceptibility
        - Record efficacy and effective relative susceptibility
        """
        sim = self.sim
        if sim.year >= self.start_year and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_rel_sus = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_rel_sus)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_rel_sus'][sim.ti] = effective_rel_sus
            self.ti += 1
        return


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_params(
            multiplier=0.5,
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the infectiousness reduction multiplier to the selected individuals.
        """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Clears an infected individual's Typhoid infection over time, reducing infectiousness.

    This product is typically used with 'InfectionClearance' intervention to
    dynamically reduce an individual's infectiousness based on clearance rates.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_params(
            clearance_rate=0.2  # Fraction of infectiousness cleared per day
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply clearance of infectiousness to the selected individuals.
        """
        sim = self.sim
        clearance = people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        people.typhoid.infectiousness[uids] -= clearance
        return


class BlockingVaccine(ss.Product):
    """
    A vaccine that blocks acquisition of infection by modifying susceptibility.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_params(
            efficacy=1.0  # Efficacy of the vaccine
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine to the specified individuals, reducing their susceptibility.
        """
        people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        return


class TyphoidVaccine(ss.Product):
    """
    Comprehensive Typhoid vaccine that affects both susceptibility and transmissibility.

    This vaccine can be configured to have different effects based on its parameters.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.define_params(
            efficacy_sus=0.5,  # Efficacy on susceptibility
            efficacy_trans=0.5  # Efficacy on transmissibility
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine to the specified individuals, reducing their susceptibility and transmissibility.
        """
        people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy_sus)
        people.typhoid.rel_trans[uids] *= (1.0 - self.pars.efficacy_trans)
        return
