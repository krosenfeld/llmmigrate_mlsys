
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

    For instance, Infectiousness is constant throughout the acute duration and is
    determined TAI (Typhoid Acute Infectiousness). This is mediated by the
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
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.Results(module=self.name)  # Updated to use ss.Results
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Treated Today')
        )
        self.initialized = True
        return

    def step(self):
        """
        Perform the treatment step.
        """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results.n_treated[self.sim.t.ti] = newly_treated
        return

    def get_eligible(self):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: allow usage of self.eligibility function if provided
        # Only agents in the acute stage of infection
        acute_uids = self.sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = self.sim.people.typhoid.ti_seek_trtmnt == self.sim.t.ti
        seeks_treatment = ss.uids(seeks_treatment)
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
        self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, label='Were treated'),
            ss.Result('n_started_tr', dtype=int, label='Started treatment')
        )
        self.initialized = True
        return

    def step(self):
        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(self.sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(self.sim, under_treatment)

        self.results.n_started_tr[self.sim.t.ti] = newly_treated
        self.results.n_treated[self.sim.t.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        infection = self.sim.people.typhoid.infectiousness < 0
        cleared_uids = treated.intersect(infection.uids)
        if len(cleared_uids):
            # Reset infectiousness
            self.sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            self.sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            self.sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = self.sim.t.ti
            self.sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = self.sim.t.ti + 1
            # Update results after modifications
            self.sim.people.typhoid.update_results()

        return

    def get_eligible(self):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: allow usage of self.eligibility function if provided
        # Only agents who are infected
        infected_uids = self.sim.people.typhoid.infected.uids

        # Those who are under treatment
        under_treatment = self.sim.people.infection_clearence.treated.uids
        untreated = ~self.sim.people.infection_clearence.treated.uids

        # and still are in the acute stage
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t         (float/arr) : probability of eligible people (chronic) being selected to receive a test
         prob_tp        (float)     : given that a person is being tested, probability of testing positive (capture uncertainty of test product/method)
         eligibility    (inds/callable) : indices OR callable that returns inds
         eligibility_kwargs (dict)  : keyword arguments passed to eligibilty() if eligibility is a function/callable with the signature eligibility(sim, **eligibility_kwargs)
         kwargs         (dict)      : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # given that a person is being tested, probability of testing positive (capture uncertainty of test product/method)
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
            ss.Result('new_positive', dtype=int, label="New Positive"),
            ss.Result('new_tested', dtype=int, label="New Tested"),
            ss.Result('positivity', dtype=float, label="Positivity")
        )
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        # Of those who were tested and are infected
        infected_uids = self.sim.people.typhoid.infected.uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        # Decide whether the test actually comes back positive
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = self.sim.t.ti
        self.ti_positive[tested_pos_uids] = self.sim.t.ti
        self.results.new_tested[self.sim.t.ti] = len(tested_uids)
        self.results.new_positive[self.sim.t.ti] = len(tested_pos_uids)
        self.results.positivity[self.sim.t.ti] = sc.safedivide(
            self.results.new_positive[self.sim.t.ti],
            self.results.new_tested[self.sim.t.ti]
        )
        return tested_uids

    def check_still_positive(self):
        # Reset if no longer infected
        infection = self.sim.people.typhoid.infectiousness < 0
        cleared_uids = ss.uids(self.sim.people.typhoid.infected.uids & infection.uids)
        self.positive[cleared_uids] = False
        return

    def check_eligibility(self):
        """ Default eligibility, do not test the same person more than once"""
        chronic_uids = (self.sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(self.sim, **self.eligibility_kwargs)
        elif callable(self.eligibility) and self.eligibility_kwargs is None:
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
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # starsim base time units are assumed to be compatible with the intervention's needs
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - self.start

        # This is the "time" vector or variable that will be evaluated.
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results.define_results(
            ss.Result('efficacy', dtype=float, label="Efficacy"),
            ss.Result('effective_value', dtype=float, label="Effective Value")
        )
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return
    
    def _get_target_baseline(self, sim):
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val
    
    def _get_target_val_arr(self, sim, idx):
        """Get target value of an attribute that is an iterable"""
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr[idx])
        return val
    
    def _set_target_val_par(self, sim, val):
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return
    
    def _set_target_val_arr(self, sim, idx, val):
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        target_attr[idx] = val
        return
    
    def step(self):
        """
        Perform the WASH step.
        """
        self.results['effective_value'][self.sim.t.ti] = self.target_baseline
        if self.sim.t.now >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(
                self.sim,
                (1.0 - self.efficacy) * self.target_baseline
            )
            self._update_results()
            self.ti += 1
        return
    
    def _update_results(self):
        self.results['efficacy'][self.sim.t.ti] = self.efficacy
        self.results['effective_value'][self.sim.t.ti] = (1.0 - self.efficacy) * self.target_baseline
        return
