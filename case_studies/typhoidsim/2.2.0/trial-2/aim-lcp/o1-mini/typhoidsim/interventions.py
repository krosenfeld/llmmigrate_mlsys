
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
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Define results
        self.results = ss.Results(module=self.name)
        self.results.define_results(
            ss.Result(name='n_treated', dtype=int, label='Treated Today')
        )
        self.initialized = True
        return

    def step(self):
        """
        Step the intervention: find eligible agents, decide who receives treatment, apply the product, and record results.
        """
        sim = self.sim  # Access the sim

        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)  # UIDs that receive treatment
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        # Update results
        self.results['n_treated'].values[sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # Default eligibility: acute agents who seek treatment today and are untreated
        acute_uids = sim.people.typhoid.acute.uids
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
    - 0. Find candidate agents:
       - a. new candidates: infected agents
       - b. previous candidates: people under treatment continue to
            be under treatment until they are no longer infected.
    - 1. Treat new candidates AND patients under treatment
    - 2. Count how many people receive treatment today and how many NEW started treatment today
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Define results
        self.results = ss.Results(module=self.name)
        self.results.define_results(
            ss.Result(name='n_treated', dtype=int, label='Were treated'),
            ss.Result(name='n_started_tr', dtype=int, label='Started treatment')
        )
        self.initialized = True
        return

    def step(self):
        """
        Step the intervention: find eligible agents, apply the product, and record results.
        """
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        # Update results
        self.results['n_started_tr'].values[sim.ti] = newly_treated
        self.results['n_treated'].values[sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed die
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                         "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            # Count again
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # Default eligibility: all infected agents
        infected_uids = sim.people.typhoid.infected.uids

        # Those who are under treatment
        under_treatment = sim.people.infection_clearence.treated.uids
        untreated = ~sim.people.infection_clearence.treated.uids

        # Old patients are those under treatment and still infected
        old_patients = infected_uids.intersect(under_treatment)
        # New patients are infected and untreated
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t         (float)     : probability of eligible people (chronic) being selected to receive a test
         prob_tp        (float)     : probability of tested people who are infected receiving a positive diagnosis (true positive)
         eligibility    (inds/callable) : indices OR callable that returns inds
         eligibility_kwargs (dict)  : keyword arguments passed to eligibilty() if eligibility is a function/callable with the signature eligibility(sim, **eligibility_kwargs)
         kwargs         (dict)      : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # probability of test being positive given tested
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
        # Define results
        self.results = ss.Results(module=self.name)
        self.results.define_results(
            ss.Result(name='new_positive', dtype=int, label="New Positive"),
            ss.Result(name='new_tested', dtype=int, label="New Tested"),
            ss.Result(name='positivity', dtype=float, label="Positivity")
        )
        # Set eligibility function if not defined
        if self.eligibility is None:
            self.eligibility = self.age_eligibility
        return

    def step(self):
        """
        Step the intervention: find eligible agents, decide who receives tests, apply the testing mechanism, and record results.
        """
        sim = self.sim

        # Reset positivity for those no longer infected
        self.check_still_positive(sim)

        # Get eligible agents
        eligible_uids = self._eligibility(sim)

        # Apply coverage distribution to decide who gets tested
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Of those who were tested, decide who is positive
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = tested_uids.intersect(infected_uids)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        # Update states and results
        if len(tested_uids):
            self.tested[tested_uids] = True
            self.ti_tested[tested_uids] = sim.ti
        if len(tested_pos_uids):
            self.positive[tested_pos_uids] = True
            self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'].values[sim.ti] = len(tested_uids)
        self.results['new_positive'].values[sim.ti] = len(tested_pos_uids)
        self.results['positivity'].values[sim.ti] = sc.safedivide(len(tested_pos_uids), len(tested_uids))

        return tested_uids

    def check_still_positive(self, sim):
        # Reset if no longer infected
        infected_uids = ~sim.people.typhoid.infected.uids
        self.positive[infected_uids] = False
        return

    def age_eligibility(self, sim):
        """ Default eligibility: chronic agents not already tested """
        chronic_uids = sim.people.typhoid.chronic.uids & ~self.tested.uids
        return chronic_uids

    def _eligibility(self, sim):
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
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
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy of this intervention
        self.efficacy = None             # current value of efficacy
        self.end = None
        self.time = None
        self.ti = 0  # time index relative to the start of the simulation
        self.target_baseline = None  # baseline value of the factor this intervention targets at the start of the simulation
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Validate parameters
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = ss.Pattern(name='efficacy',
                                               pars={'efficacy': self.efficacy_pattern})
        
        # Define results
        self.results = ss.Results(module=self.name)
        self.results.define_results(
            ss.Result(name='efficacy', dtype=float, label='Efficacy'),
            ss.Result(name='effective_value', dtype=float, label='Effective Value')
        )
        
        return

    def step(self):
        """
        Apply the intervention's efficacy pattern over time to modulate target attributes.
        """
        sim = self.sim

        self.results['effective_value'].values[sim.ti] = self.target_baseline
        if sim.t.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Apply efficacy to the target attribute
            target_value = getattr_nested(sim, self.target_attr_path)
            new_target = (1.0 - self.efficacy) * self.target_baseline
            set_nested(sim, self.target_attr_path, new_target)
            self.results['efficacy'].values[sim.ti] = self.efficacy
            self.results['effective_value'].values[sim.ti] = new_target
            self.ti += 1
        return
    
    # Helper functions to access nested attributes
    def _get_target_baseline(self, sim):
        val = getattr_nested(sim, self.target_attr_path)
        self.target_baseline = val
        return val

    def _set_target_val(self, sim, val):
        set_nested(sim, self.target_attr_path, val)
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


class environmental_trapezoidal_modulation(WASH):
    """
    Use trapezoidal modulation to adjust environmental factors.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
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

    def step(self):
        super().step()
        return


class behavioral_change(WASH):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.

    In starsim behavioural changes will be represented by a reduction in each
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
        """
        Apply behavioral changes to reduce susceptibility.
        """
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(sim.year)
            self.time = self.time[1:]
            new_target = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val(sim, new_target)
            self.results['efficacy'].values[sim.ti] = self.efficacy
            self.results['effective_value'].values[sim.ti] = new_target
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, **kwargs):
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

    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            clearence_rate=0.2  # in fraction of infectiousness CFUs per day that are cleared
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


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=1.0
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected).

    Args:
        efficacy (float): efficacy of the vaccine (0<=efficacy<=1)
        leaky (bool): see above
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__()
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
            # Use a blocking vaccine: for each uid, decide if the vaccine takes (1-p), set rel_sus to 0
            blocking_dist = ss.bernoulli(p=1.0 - self.pars.efficacy)
            will_block = blocking_dist.filter(uids)
            people.typhoid.rel_sus[will_block] *= 0.0
        return
