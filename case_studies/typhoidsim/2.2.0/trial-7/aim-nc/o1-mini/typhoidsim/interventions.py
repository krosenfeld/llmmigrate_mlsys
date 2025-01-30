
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
__all__ += ['acute_treatment', 'infection_clearance', 'vaccination_with_waning']
# Interventions applied to the environment or environmental transmission
__all__ += ['shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
            'environmental_seasonality', 'environmental_trapezoidal_modulation']
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['behavioral_change']
# Products
__all__ += ['infectiousness_redux', 'infectiousness_clearance', 'blocking_vaccine',
            'typhoid_vaccine']


# -- Treatments
class acute_treatment(ss.Intervention):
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
       - a. new candidates: acute agents who are untreated and would
            seek treatment today
       - b. previous candidates: acute agents under treatment continue to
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
        self.coverage_dist = ss.Distribution('bernoulli', p=self.prob)
        self.treated = np.zeros(self.sim.n_agents, dtype=bool)  # Updated for SS v2.2.0
        self.results = {}
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results['n_treated'] = np.zeros(sim.n_steps, dtype=int)
        self.initialized = True
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_mask = self.coverage_dist.sample(len(new_candidates))  # Updated for SS v2.2.0
        receive_uids = new_candidates[receive_mask]
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.timestep] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experiencing the acute stage of infection
        acute_uids = sim.people.typhoid.acute_agents
        # Those who would seek treatment today
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.timestep
        new_candidates = acute_uids[seeks_treatment[acute_uids]]
        return new_candidates


class infection_clearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "infectiousness_clearance" product, which
    results in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level at every timestep.

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. new candidates: infected agents
       - b. previous candidates: people under treatment continue to
            be under treatment until they are no longer infected.
    - 2. Treat new candidates AND patients under treatment
    - 3. Count how many people receive treatment today and how many NEW started treatment today
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = np.zeros(self.sim.n_agents, dtype=bool)  # Updated for SS v2.2.0
        self.results = {}
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results['n_treated'] = np.zeros(sim.n_steps, dtype=int)
        self.results['n_started_tr'] = np.zeros(sim.n_steps, dtype=int)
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

        self.results['n_started_tr'][sim.timestep] = newly_treated
        self.results['n_treated'][sim.timestep] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated_uids = np.concatenate((new_patients, under_treatment))
        cleared_mask = sim.people.typhoid.infectiousness[treated_uids] < 0
        cleared_uids = treated_uids[cleared_mask]
        if len(cleared_uids) > 0:
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                getattr(sim.people.typhoid, f"{state}_agents")[cleared_uids] = False

            # Reset time-related states
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtmnt",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                setattr(sim.people.typhoid, state, np.nan, where=cleared_uids)

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.recovered_agents[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.timestep
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.timestep + 1

            # Update results after state changes
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents who are infected
        infected_uids = sim.people.typhoid.infected_agents

        # Those who are under treatment
        under_treatment = self.treated[infected_uids]
        new_patients = infected_uids[~under_treatment]

        return new_patients, infected_uids[under_treatment]


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t              (float)     : probability of eligible people (chronic) being selected to receive a test
         prob_tp             (float)     : probability of tested people who are infected receiving a positive diagnosis (true positive)
         eligibility         (inds/callable) : indices OR callable that returns inds
         eligibility_kwargs  (dict)      : keyword arguments passed to eligibility() if eligibility is a function/callable with the signature eligibility(sim, **eligibility_kwargs)
         kwargs              (dict)      : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.Distribution('bernoulli', p=self.prob_t)
        self.test_dist = ss.Distribution('bernoulli', p=self.prob_tp)
        self.tested = np.zeros(self.sim.n_agents, dtype=bool)  # Updated for SS v2.2.0
        self.positive = np.zeros(self.sim.n_agents, dtype=bool)  # Updated for SS v2.2.0
        self.ti_tested = np.full(self.sim.n_agents, np.nan)  # Updated for SS v2.2.0
        self.ti_positive = np.full(self.sim.n_agents, np.nan)  # Updated for SS v2.2.0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results['new_positive'] = np.zeros(sim.n_steps, dtype=int)
        self.results['new_tested'] = np.zeros(sim.n_steps, dtype=int)
        self.results['positivity'] = np.zeros(sim.n_steps, dtype=float)

        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        self.initialized = True
        return

    def apply(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.p = self.prob_t  # Update probability
        self.test_dist.p = self.prob_tp  # Update probability
        tested_mask = self.coverage_dist.sample(len(eligible_uids))
        tested_uids = eligible_uids[tested_mask]
        
        # Of those who were tested and are infected
        infected_uids = sim.people.typhoid.infected_agents
        are_pos_uids = np.intersect1d(infected_uids, tested_uids, assume_unique=True)
        
        # Decide whether the test actually comes back positive
        tested_pos_mask = self.test_dist.sample(len(are_pos_uids))
        tested_pos_uids = are_pos_uids[tested_pos_mask]
        
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.timestep
        self.ti_positive[tested_pos_uids] = sim.timestep
        self.results['new_tested'][sim.timestep] = len(tested_uids)
        self.results['new_positive'][sim.timestep] = len(tested_pos_uids)
        self.results['positivity'][sim.timestep] = (
            self.results['new_positive'][sim.timestep] / 
            self.results['new_tested'][sim.timestep] if self.results['new_tested'][sim.timestep] > 0 else 0.0
        )
        return tested_uids

    def check_still_positive(self, sim):
        # Reset if no longer infected
        non_infected_uids = ~sim.people.typhoid.infected_agents
        self.positive[non_infected_uids] = False
        return

    def check_eligibility(self, sim):
        """ Default eligibility: do not test the same person more than once """
        chronic_uids = sim.people.typhoid.chronic_agents
        eligible_uids = chronic_uids[~self.tested[chronic_uids]]
        return eligible_uids

    def _eligibility(self, sim):
        if callable(self.eligibility):
            return self.eligibility(sim, **(self.eligibility_kwargs or {}))
        else:
            return self.eligibility


# -- Environmental interventions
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
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy of this intervention
        self.efficacy = None
        self.time = None
        self.ti = 0  # time index relative to the start of the simulation
        self.target_baseline = None  # baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        # starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.parameters['start']
        if self.dur is None:
            self.dur = sim.parameters['end'] - sim.parameters['start']

        # This is the "time" vector or variable that will be evaluated.
        # time = 0 represents time relative to the start of the temporal pattern.
        self.time = np.arange(0, self.dur, sim.dt)
        self.results['efficacy'] = np.zeros(sim.n_steps)
        self.results['effective_value'] = np.zeros(sim.n_steps)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        self.initialized = True
        return

    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def _get_target_val_arr(self, sim, idx):
        """Get target value of an attribute that is iterable"""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)[idx]
        return val

    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def _set_target_val_arr(self, sim, idx, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        target_attr_array = getattr(attr, target_attr)
        target_attr_array[idx] = val
        setattr(attr, target_attr, target_attr_array)
        return

    def apply(self, sim):
        self.results['effective_value'][sim.timestep] = self.target_baseline
        current_year = sim.year
        if current_year >= self.start and self.ti < len(self.time):
            self.efficacy = self.efficacy_pattern.evaluate(self.time[self.ti])
            updated_value = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val_par(sim, updated_value)
            self.results['efficacy'][sim.timestep] = self.efficacy
            self.results['effective_value'][sim.timestep] = updated_value
            self.ti += 1
        return

    def update_results(self, sim):
        self.results['efficacy'][sim.timestep] = self.efficacy
        self.results['effective_value'][sim.timestep] = (1.0 - self.efficacy) * self.target_baseline
        return


class shedding_reduction(WASH):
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

    def apply(self, sim):
        super().apply(sim)
        return


class environmental_exposure_reduction(WASH):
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

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        super().apply(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Results in a reduction of the relative exposure to the environment
    due to crop irrigation, health inspections of food vendors.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        current_year = sim.year
        if current_year >= self.start and self.ti < len(self.time):
            self.efficacy = self.efficacy_pattern.evaluate(self.time[self.ti])
            updated_value = self.efficacy * self.target_baseline
            self._set_target_val_par(sim, updated_value)
            self.results['efficacy'][sim.timestep] = self.efficacy
            self.results['effective_value'][sim.timestep] = updated_value
            self.ti += 1
        return


class environmental_cleanup(WASH):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        current_year = sim.year
        if current_year >= self.start and self.ti < len(self.time):
            efficacy = self.efficacy_pattern.evaluate(self.time[self.ti])
            updated_val = (1.0 - efficacy) * self._get_target_val_arr(sim, sim.timestep - 1)
            self._set_target_val_arr(sim, sim.timestep - 1, updated_val)
            self.results['efficacy'][sim.timestep] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.

    In starsim, behavioral changes will be represented by a reduction in each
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

    def apply(self, sim):
        current_year = sim.year
        if current_year >= self.start and self.ti < len(self.time):
            efficacy = self.efficacy_pattern.evaluate(self.time[self.ti])
            updated_val = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, updated_val)
            self.results['efficacy'][sim.timestep] = efficacy
            self.ti += 1
        return


# Environmental modulation
class environmental_seasonality(ss.Intervention):
    """
    Use the mechanism of interventions to increase the number of CFUs in the environment.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # pattern of seasonal cfu
        self.time = None
        self.ti = 0
        self.results = {}
        return

    def init_pre(self, sim):
        # starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.parameters['start']
        if self.dur is None:
            self.dur = sim.parameters['end'] - sim.parameters['start']

        # This is the "time" variable that will be evaluated
        self.time = np.arange(0, self.dur, sim.dt)
        self.results['seasonal_cfu'] = np.zeros(sim.n_steps)

        self.initialized = True
        return

    def apply(self, sim):
        current_year = sim.year
        if current_year >= self.start and self.ti < len(self.time):
            seasonal_cfu = self.pattern.evaluate(self.time[self.ti])
            env_pool = sim.demographics.environmentalpool
            current_cfu = env_pool.sv.cfu_conc[sim.timestep - 1]
            volume = env_pool.pars.volume
            new_cfu = (current_cfu * volume + seasonal_cfu) / volume
            env_pool.sv.cfu_conc[sim.timestep - 1] = new_cfu
            self.results['seasonal_cfu'][sim.timestep] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pars = sc.mergedicts({'multiplier': 0.5}, pars)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars['multiplier']
        return


class infectiousness_clearance(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pars = sc.mergedicts({'clearance_rate': 0.2}, pars)  # Fraction of infectiousness cleared per day
        return

    def administer(self, sim, uids):
        # Estimate how many CFUs are cleared in one timestep
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars['clearance_rate'] / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning.
    NOTE: This case is a bit special because it aggregates vaccine protection and the immune
    system. Immunity waning could be handled in the disease, or there could be a module that is
    called immune_system and it could have different responses depending on the product.
    Maybe it's the job for a connector?

    Args:
         prob           (float/array) : probability of eligible population getting vaccinated, by default it is interpreted as an annual probability
         annual_prob    (bool)         : whether prob represents an annual probability or a per-time-step probability
         booster_prob   (float)        : conditional probability of receiving a booster dose given that an individual has received their first dose
         dose_interval  (float)        : the interval of time in years between an individual receiving their first dose and their booster
         age_pars       (dict)         : a dictionary with min_age and max_age to determine the age group who is eligible
         label          (str)          : the name of vaccination strategy
         kwargs         (dict)         : passed to Intervention()
    """
    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # Number of years between 1st dose and booster dose
        self.age_pars = sc.mergedicts({'min_age': 0, 'max_age': 100}, age_pars or {})
        self.coverage_dist = ss.Distribution('bernoulli', p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = np.zeros(self.sim.n_agents, dtype=bool)  # Updated for SS v2.2.0
        self.t_vaccinated = np.full(self.sim.n_agents, np.nan)    # Time (year) of vaccination
        self.a_vaccinated = np.full(self.sim.n_agents, np.nan)    # Age at vaccination
        self.t_to_booster = np.full(self.sim.n_agents, np.nan)    # Time until needing booster
        self.n_doses = np.zeros(self.sim.n_agents, dtype=int)
        self.debug = debug
        if self.debug:
            self.results['immunity'] = np.zeros((self.sim.n_steps, self.sim.n_agents))
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.debug:
            self.results['immunity'] = np.zeros((sim.n_steps, sim.n_agents))
        return

    def age_eligibility(self, sim):
        is_eligible = (sim.people.age >= self.age_pars['min_age']) & (sim.people.age < self.age_pars['max_age'])
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        """
        This is the immunity response to a vaccine. The acquired immunity wanes
        over time.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time, in calendar years, when the individual received the vaccine
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        immunity = max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay)
        immunity = np.clip(immunity, 0.0, 1.0)
        module.immunity_acquired[uids] = immunity
        return

    def apply(self, sim):
        """
        Deliver the diagnostics by finding who's eligible, and apply the product, only once.
        """
        if sim.year < self.start_year or sim.year > self.end_year:
            return

        # Update booster timers
        self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt

        # Determine current timestep index for probability arrays
        ti = sim.timestep

        # Vaccination probability for this timestep
        prob = self.prob[ti] if ti < len(self.prob) else self.prob[-1]

        # Check eligibility by age for first dose
        is_eligible = self.check_eligibility(sim)

        # Select never vaccinated
        is_eligible_not_vax = is_eligible & ~self.vaccinated

        # Sample new vaccinations
        self.coverage_dist.p = prob
        new_vaccinations = self.coverage_dist.sample(len(is_eligible_not_vax))
        new_accept_uids = np.where(is_eligible_not_vax)[0][new_vaccinations]

        if len(new_accept_uids) > 0:
            self.vaccinated[new_accept_uids] = True
            self.t_vaccinated[new_accept_uids] = sim.year
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids] = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval  # Set the timer for booster

        # Handle boosters
        booster_prob = self.booster_prob[ti] if ti < len(self.booster_prob) else self.booster_prob[-1]
        if booster_prob > 0.0:
            is_eligible_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
            booster_sample = ss.Distribution('bernoulli', p=booster_prob).sample(len(is_eligible_booster))
            booster_uids = np.where(is_eligible_booster)[0][booster_sample]
            if len(booster_uids) > 0:
                self.t_vaccinated[booster_uids] = sim.year
                self.a_vaccinated[booster_uids] = sim.people.age[booster_uids]
                self.t_to_booster[booster_uids] = np.inf  # Reset booster timer
                self.n_doses[booster_uids] += 1

        vaccinated_uids = np.where(self.vaccinated)[0]
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results['immunity'][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection. If the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pars = sc.mergedicts({'efficacy': 1.0}, pars)
        return

    def administer(self, people, uids):
        """ Apply the vaccine to the requested uids. """
        people.typhoid.susceptibility[uids] -= self.pars['efficacy'] * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vaccine):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected).

    Args:
        efficacy (float): efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): see above
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pars = sc.mergedicts({'efficacy': 0.9, 'leaky': True}, pars)
        return

    def administer(self, people, uids):
        if self.pars['leaky']:
            people.typhoid.rel_sus[uids] *= (1 - self.pars['efficacy'])
        else:
            protection = np.random.binomial(1, 1 - self.pars['efficacy'], size=len(uids))
            people.typhoid.rel_sus[uids] *= protection
        return
