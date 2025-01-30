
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
    determined by the module's parameters. This is mediated by the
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
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            self.sim.people.typhoid.infectiousness[receive_uids] *= self.product.pars.multiplier
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return

    def get_eligible(self):
        """ Get eligible candidates for treatment """
        # Use custom eligibility function if provided
        if callable(self.eligibility):
            eligible_uids = self.eligibility(self.sim)
        else:
            # Default eligibility: acute and not yet treated
            eligible_uids = self.sim.people.typhoid.acute.uids
            eligible_uids = eligible_uids.intersect(~self.sim.people.typhoid.treated.uids)
        return eligible_uids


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
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Were treated'),
            ss.Result('n_started_tr', dtype=int, label='Started treatment')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(self.sim, new_patients)
            self.sim.people.typhoid.treated[new_patients] = True

        if under_treatment:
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
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            self.sim.people.typhoid.recovered[cleared_uids] = True
            self.sim.people.typhoid.ti_recovered[cleared_uids] = self.sim.t.ti
            self.sim.people.typhoid.ti_susceptible[cleared_uids] = self.sim.t.ti + 1

            # Update results in the disease module
            self.sim.diseases.typhoid.update_results()
    
        return

    def get_eligible(self):
        """ Get eligible candidates for treatment """
        # Use custom eligibility function if provided
        if callable(self.eligibility):
            return self.eligibility(self.sim)
        else:
            # Default eligibility: infected agents
            infected_uids = self.sim.people.typhoid.infected.uids
            # Those who are under treatment
            under_treatment = self.sim.people.typhoid.treated.uids
            untreated = ~self.sim.people.typhoid.treated.uids
            old_patients = infected_uids.intersect(under_treatment)
            new_patients = infected_uids.intersect(untreated)
            return new_patients, old_patients


# -- Environmental interventions
class shedding_reduction(ss.Intervention):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product modifies environmental shedding rates directly
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return


class environmental_cleanup(ss.Intervention):
    """
    Results in a reduction in shedding due to an intervention.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product modifies environmental parameters directly
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return


class environmental_exposure_reduction(ss.Intervention):
    """
    Results in a reduction in frequency of exposure due to interventions such
    as dietary changes, crop irrigation, health inspections of food vendors.
    
    Efficacy for this intervention is a multiplier on the dose.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product modifies exposure rates directly
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return


class environmental_seasonality(ss.Intervention):
    """
    Modulates environmental parameters based on seasonal patterns.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product modifies seasonal environmental parameters directly
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return


class environmental_trapezoidal_modulation(ss.Intervention):
    """
    Applies a trapezoidal modulation to environmental parameters.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ Step the intervention: find eligible, apply coverage, administer product, and update results """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product applies trapezoidal modulation to environmental parameters
        self.results['n_treated'][self.sim.t.ti] = newly_treated
        return


class behavioral_change(ss.Intervention):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.
    
    In starsim, behavioral changes will be represented by a reduction in each
    agent's relative susceptibility and transmissibility.
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        return

    def init_pre(self):
        """ Initialize the intervention and define results """
        super().init_pre()
        self.define_results(
            ss.Result('n_treated', dtype=int, label='Number treated today')
        )
        return

    def step(self):
        """ 
        Step the intervention: find eligible agents, apply coverage, administer product, and update results.
        """
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(self.sim.people, receive_uids)
            # Assuming product modifies susceptibility and transmissibility directly
        self.results['n_treated'][self.sim.t.ti] = newly_treated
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
        """ Apply the infectiousness reduction to the specified UIDs """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Clears an individual's typhoid infectiousness over time.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            clearence_rate=0.2  # fraction of infectiousness cleared per day
        )
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self):
        """ Initialize the product """
        super().init_pre()
        self.initialized = True
        return

    def administer(self, sim, uids):
        """ Apply the clearence to the specified UIDs """
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.t.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection; if the level is 1.0, it can acquire the infection.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=1.0
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """ Apply the vaccine to the specified UIDs """
        people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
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
    
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """ Apply the vaccine to the specified UIDs """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            outcomes = self.sim.dists.bernoulli(p=1 - self.pars.efficacy).rvs(n=len(uids))
            blocking = uids[outcomes]
            people.typhoid.rel_sus[blocking] = 0.0
        return
