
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
        self.treated = ss.BoolArr(name='treated')  # Updated to use keyword argument
        self.results = ss.Results(module=self.name)
        # Initialize specific results for this intervention
        self.results += ss.Result(name='n_treated', label="Treated today", dtype=int, shape=self.sim.pars.npts if self.sim else None, module=self.name)
        self.initialized = True
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Update result shapes now that sim is available
        if self.sim:
            self.results['n_treated'].shape = self.sim.pars.npts
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            if self.product:
                self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
            # How many accepted and started treatment today
        if self.sim:
            self.results['n_treated'][sim.ti] = newly_treated
        return receive_uids

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        acute_uids = sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.ti
        seeks_treatment_uids = sim.people.typhoid.ti_seek_trtmnt.filter(seeks_treatment)
        new_candidates = acute_uids.intersect(seeks_treatment_uids)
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
        self.treated = ss.BoolArr(name='treated')  # Updated to use keyword argument
        self.results = ss.Results(module=self.name)
        # Initialize specific results for this intervention
        self.results += ss.Result(name='n_treated', label="Were treated", dtype=int, shape=self.sim.pars.npts if self.sim else None, module=self.name)
        self.results += ss.Result(name='n_started_tr', label="Started treatment", dtype=int, shape=self.sim.pars.npts if self.sim else None, module=self.name)
        self.initialized = True
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        # Update result shapes now that sim is available
        if self.sim:
            self.results['n_treated'].shape = self.sim.pars.npts
            self.results['n_started_tr'].shape = self.sim.pars.npts
        return
    
    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            if self.product:
                self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            if self.product:
                self.product.administer(sim, under_treatment)

        if self.sim:
            self.results['n_started_tr'][sim.ti] = newly_treated
            self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect(sim.people.typhoid.infectiousness < 0)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.ti
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.ti + 1
            # Count again
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        infected_uids = sim.people.typhoid.infected.uids

        # Those who are under treatment
        under_treatment = sim.people.infection_clearence.treated.uids
        untreated = ~sim.people.infection_clearence.treated.uids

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
         prob_tp        (float)     : probability of tested people who are infected receiving a positive diagnosis (true positive)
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
        self.tested = ss.BoolArr(name='tested', default=False)     # Updated to use keyword argument
        self.positive = ss.BoolArr(name='positive', default=False) # Updated to use keyword argument
        self.ti_tested = ss.FloatArr(name='ti_tested')
        self.ti_positive = ss.FloatArr(name='ti_positive')
        self.results = ss.Results(module=self.name)
        # Initialize specific results for this diagnostic
        self.results += ss.Result(name='new_positive', label="New Positive", dtype=int, shape=sim.pars.npts if self.sim else None, module=self.name)
        self.results += ss.Result(name='new_tested', label="New Tested", dtype=int, shape=sim.pars.npts if self.sim else None, module=self.name)
        self.results += ss.Result(name='positivity', label="Positivity", dtype=float, shape=sim.pars.npts if self.sim else None, module=self.name)
        self.initialized = True
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Update result shapes now that sim is available
        if self.sim:
            self.results['new_positive'].shape = self.sim.pars.npts
            self.results['new_tested'].shape = self.sim.pars.npts
            self.results['positivity'].shape = self.sim.pars.npts
        return

    def apply(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        # Of those who were tested and are infected
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        # Decide whether the test actually comes back positive
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti
        if self.sim:
            self.results['new_tested'][sim.ti] = len(tested_uids)
            self.results['new_positive'][sim.ti] = len(tested_pos_uids)
            self.results['positivity'][sim.ti] = sc.safedivide(self.results['new_positive'][sim.ti], self.results['new_tested'][sim.ti])
        return tested_uids

    def check_still_positive(self, sim):
        # Reset if no longer infected
        infected_uids = ~sim.people.typhoid.infected.uids
        self.positive[infected_uids] = False
        return

    def check_eligibility(self, sim):
        """ Default eligibility, do not test the same person more than once"""
        chronic_uids = sim.people.typhoid.chronic.uids & ~self.tested.uids
        return chronic_uids

    def _eligibility(self, sim):
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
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
        self.efficacy = None               # current value of efficacy
        self.end = None
        self.time = None
        self.ti = 0  # time index relative to the start of the simulation
        self.target_baseline = None  # baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        # starsim base time units are in years, but the base unit of typhoid is days
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # This is the "time" vector or variable that will be evaluated.
        # time = 0 represents time relative to the start of the temporal pattern.
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results += ss.Result(name='efficacy', label="Efficacy", dtype=float, shape=len(self.time), module=self.name)
        self.results += ss.Result(name='effective_value', label="Effective value", dtype=float, shape=len(self.time), module=self.name)  # The effective value of the parameter that this intervention modulates.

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
        """Get target value of an attribute that is an iterable"""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr[idx])
        return val

    def _set_target_val_par(self, sim, val):
        """Set target value for a scalar parameter"""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def _set_target_val_arr(self, sim, idx, val):
        """Set target value for an array parameter"""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        target_attr[idx] = val
        return

    def apply(self, sim):
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(sim)
            self.ti += 1
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline
        return
