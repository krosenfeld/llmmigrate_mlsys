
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
__all__ += ['shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
            'environmental_seasonality', 'environmental_trapezoidal_modulation']
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += ['infectiousness_redux', 'infectiousness_clearence', 'blocking_vaccine',
            'typhoid_vaccine']


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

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
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.Results(module=self)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Number Treated')
        )
        self.initialized = True
        return

    def step(self):
        new_candidates = self.get_eligible(self.sim)
        receive_uids = self.coverage_dist.rvs(n=len(new_candidates))
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return receive_uids

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: incorporate self.eligibility if defined
        # Only agents in the acute stage of infection
        acute_uids = self.sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = (self.sim.people.typhoid.ti_seek_trtmnt == self.sim.t.ti).uids
        # New candidates are acute agents seeking treatment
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
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Number Treated'),
            ss.Result('n_started_tr', dtype=int, label='Number Started Treatment')
        )
        self.results.define_results(
            ss.Result('positivity', dtype=float, label='Positivity')
        )
        self.initialized = True
        return

    def step(self):
        new_patients, under_treatment = self.get_eligible(self.sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(self.sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(self.sim, under_treatment)

        self.results['n_started_tr'][self.sim.t.ti] = newly_treated
        self.results['n_treated'][self.sim.t.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((self.sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            self.sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in [
                "prepatent",
                "acute",
                "subclinical",
                "chronic",
            ]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            self.sim.people.typhoid.recovered[vaccinated_uids] = True
            self.sim.people.typhoid.ti_recovered[vaccinated_uids] = self.sim.t.now('year')
            self.sim.people.typhoid.ti_susceptible[vaccinated_uids] = self.sim.t.now('year') + 1
            # Count again
            self.sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: incorporate self.eligibility if defined
        # Only agents who are infected
        infected_uids = self.sim.people.typhoid.infected.uids

        # Those who are under treatment
        under_treatment = self.sim.people.infection_clearence.treated.uids
        untreated = (~self.sim.people.infection_clearence.treated).uids

        # Old patients are infected and under treatment
        old_patients = infected_uids.intersect(under_treatment)
        # New patients are infected and not yet under treatment
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t         (float/arr) : probability of eligible people (chronic) being selected to receive a test
         prob_tp        (float/arr) : given that a person is being tested, probability of testing positive (true positive)
         eligibility    (inds/callable) : indices OR callable that returns inds
         eligibility_kwargs (dict)  : keyword arguments passed to eligibility() if eligibility is a function/callable with the signature eligibility(sim, **eligibility_kwargs)
         kwargs         (dict)      : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Given that a person is being tested, probability of testing positive
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('new_positive', dtype=int, label='New Positive'),
            ss.Result('new_tested', dtype=int, label='New Tested'),
            ss.Result('positivity', dtype=float, label='Positivity')
        )
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.run(inds=len(eligible_uids))
        # Of those who are tested and infected
        infected_uids = self.sim.people.typhoid.infected.uids
        are_pos_uids = tested_uids.intersect(infected_uids)
        # Decide whether the test actually comes back positive
        self.test_dist.set(p=self.prob_tp)
        tested_pos_uids = self.test_dist.run(inds=len(are_pos_uids))
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = self.sim.t.now('year')
        self.ti_positive[tested_pos_uids] = self.sim.t.now('year')
        self.results['new_tested'][self.sim.t.ti] = len(tested_uids)
        self.results['new_positive'][self.sim.t.ti] = len(tested_pos_uids)
        self.results['positivity'][self.sim.t.ti] = sc.safedivide(
            self.results['new_positive'][self.sim.t.ti],
            self.results['new_tested'][self.sim.t.ti]
        )
        return tested_uids

    def check_still_positive(self):
        # Reset if no longer infected
        cleared_uids = (self.sim.people.typhoid.infectiousness < 0).uids
        self.positive[cleared_uids] = False
        return

    def check_eligibility(self):
        """ Default eligibility: do not test the same person more than once """
        chronic_uids = (self.sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(self.sim, **self.eligibility_kwargs)
        elif callable(self.eligibility):
            return self.eligibility(self.sim)
        else:  # Assume self.eligibility is an array of uids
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
        self.dur   = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy of this intervention
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0  # time index relative to the start of the simulation
        self.target_baseline = None  # baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        # Define the "time" vector that will be evaluated
        self.time = np.arange(0, self.dur, sim.pars.dt)
        self.results.define_results(
            ss.Result('efficacy', dtype=float, label='Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective Value')
        )

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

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
        setattr(attr, target_attr, target_attr[idx] = val)
        return

    def step(self):
        self.results['effective_value'][self.sim.t.ti] = self.target_baseline
        if self.sim.t.now('year') >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern[self.ti]
            self.efficacy = self.efficacy_pattern.scenarios[self.ti]
            self.time = self.time[1:]
            self._set_target_val_par(self.sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(self.sim)
            self.ti += 1
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.t.ti] = self.efficacy
        self.results['effective_value'][sim.t.ti] = (1.0 - self.efficacy) * self.target_baseline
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

    def step(self):
        super().step()
        return


class environmental_exposure_reduction(WASH):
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
        self.target_attr_path = ['diseases', 'typhoid', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        if self.sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern[self.ti]
            self.time = self.time[1:]
            val = self._get_target_val_arr(sim=self.sim, idx=sim.t.ti-1)
            r_val = (1.0 - efficacy) * val
            self._set_target_val_arr(sim=self.sim, idx=self.sim.t.ti-1, val=r_val)
            self.results['efficacy'][self.sim.t.ti] = efficacy
            self.ti += 1
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Results in a reduction of the relative exposure to the environment
    by crop irrigation, health inspections of food vendors.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        if self.sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern[self.ti]
            self.time = self.time[1:]
            val = self._get_target_val_arr(sim=self.sim, idx=self.sim.t.ti-1)
            r_val = (1.0 - efficacy) * val
            self._set_target_val_arr(sim=self.sim, idx=self.sim.t.ti-1, val=r_val)
            self.results['efficacy'][self.sim.t.ti] = efficacy
            self.ti += 1
        return


class environmental_cleanup(WASH):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'environmentalpool', 'sv', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        super().step()
        return


class environmental_seasonality(ss.Intervention):
    """
    Use the mechanism of interventions to increase the number of CFUs in the environment.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # pattern of seasonal cfu
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.Results(module=self)
        return

    def init_pre(self, sim):
        # starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        # This is the "time" variable that will be evaluated
        self.time = np.arange(0, self.dur, sim.pars.dt)
        self.results.define_results(
            ss.Result('seasonal_cfu', dtype=float, label='Seasonal CFUs')
        )
        self.initialized = True

        return

    def step(self, sim):
        if self.sim.t.now('year') >= self.start and len(self.time):
            seasonal_cfu = self.pattern[self.ti]
            self.time = self.time[1:]
            val = self.sim.demographics.environmentalpool.sv.cfu_conc[self.sim.t.ti-1] * \
                  self.sim.demographics.environmentalpool.pars.volume
            self.sim.demographics.environmentalpool.sv.cfu_conc[self.sim.t.ti-1] = (val + seasonal_cfu) / \
                  self.sim.demographics.environmentalpool.pars.volume
            self.results['seasonal_cfu'][self.sim.t.ti] = seasonal_cfu
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.

    In starsim behavioral changes will be represented by a reduction in each
    agent's relative susceptibility and transmissibility.
    """

    def __init__(self, **kwargs):
        super().__init__(*args, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        if self.sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern[self.ti]
            self.time = self.time[1:]
            val = self._get_target_baseline(sim=self.sim)
            new_val = (1.0 - efficacy) * val
            self._set_target_val_par(sim=self.sim, val=new_val)
            self.results['efficacy'][self.sim.t.ti] = efficacy
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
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
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            clearence_rate=0.2  # fraction of infectiousness CFUs per day that are cleared
        )
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # Estimate how many CFUs are cleared in one timestep
        clearence = sim.people.typhoid.infectiousness[uids] * \
                    (self.pars.clearence_rate / day2year) * sim.pars.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        # **kwargs: years=None, start_year=None, end_year=None, prob=None, annual_prob=True,
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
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
            self.results = ss.Results(module=self)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('immunity', dtype=float, shape=(sim.pars.dur, sim.pars.n_agents), label='Acquired Immunity')
        )
        self.initialized = True
        return

    def apply(self, sim):
        vaccinated_uids = self.vaccinated.uids
        if self.sim.t.now('year') >= self.start_year and self.sim.t.now('year') <= self.end_year:
            # Update booster timers
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.pars.dt

            # Vaccinate new candidates
            prob = self.prob[self.sim.t.ti]
            is_eligible = self.check_eligibility()
            is_eligible_not_vax = is_eligible & ~self.vaccinated
            self.coverage_dist.set(p=self.prob)
            new_accept_uids = self.coverage_dist.run(inds=len(is_eligible_not_vax))
            if len(new_accept_uids):
                # Update people's state and dates
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = self.sim.t.now('year')
                self.a_vaccinated[new_accept_uids] = self.sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval   # set the timer to get the booster

            # Vaccinate boosters
            booster_prob = self.booster_prob[self.sim.t.ti]
            if booster_prob > 0.0:
                is_eligible_booster = self.vaccinated & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.run(inds=len(is_eligible_booster))
                self.t_vaccinated[new_booster_uids] = self.sim.t.now('year')
                self.a_vaccinated[new_booster_uids] = self.sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf  # reset time for those who received the booster
                self.n_doses[new_booster_uids] += 1

        # Update acquired immunity
        self.update_acquired_immunity(sim, vaccinated_uids)
        # Update relative susceptibility based on acquired immunity
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results['immunity'][self.sim.t.ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated.uids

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
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(
                sim.t.now('year'), t_vaccinated, fixed_immunity, decay
            ), a_min=0.0, a_max=1.0
        )
        return


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=1.0,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
        return


class typhoid_vaccine(ss.Vx):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected).
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
        return
