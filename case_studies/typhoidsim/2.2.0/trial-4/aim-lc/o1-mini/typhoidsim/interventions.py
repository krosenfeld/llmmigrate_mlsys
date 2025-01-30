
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

    This intervention uses the "infectiousness_redux" product, which results in an effective 
    reduction in shedding by reducing an agent's infectiousness level.

    The basic mechanics of this treatment are:
    - Find eligible acute agents who seek treatment today.
    - Apply the "infectiousness_redux" product to those agents.
    - Record the number of treated agents.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = ss.FloatArr(name='prob_t', values=sc.promotetoarray(prob))
        self.eligibility_fn = eligibility
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr(name='treated', default=False)
        self.results.define_results(
            ss.Result(name='n_treated', dtype=int, label='Number treated today')
        )
        self.product = product
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_result('n_treated', dtype=int, label='Number treated today')
        self.initialized = True
        return

    def step(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            if self.product is not None:
                self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][self.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new acute patients
        who are seeking treatment today.
        """
        if callable(self.eligibility_fn):
            eligible_uids = self.eligibility_fn(sim)
        else:
            # Default eligibility: acute agents seeking treatment today
            acute_uids = sim.people.typhoid.statesdict['acute'].uids
            seeks_treatment = (sim.people.typhoid.statesdict['ti_seek_trtmnt'] == sim.ti).uids
            eligible_uids = acute_uids.intersect(seeks_treatment)
        return eligible_uids


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic).

    This intervention uses the "infectiousness_clearence" product, which results in 
    an effective reduction in shedding by reducing an agent's infectiousness level.
    
    The basic mechanics of this treatment are:
    - Find all infected agents, including those already under treatment.
    - Apply the "infectiousness_clearence" product to those agents.
    - Record the number of treated agents and those who started treatment today.
    - Handle the clearing of infectiousness and resetting of states if necessary.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility_fn = eligibility
        self.product = product
        self.treated = ss.BoolArr(name='treated', default=False)
        self.results.define_results(
            ss.Result(name='n_treated', dtype=int, label='Number treated today'),
            ss.Result(name='n_started_tr', dtype=int, label='Started treatment today')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_result('n_treated', dtype=int, label='Number treated today')
        self.results.define_result('n_started_tr', dtype=int, label='Started treatment today')
        self.results.define_result('cmr', dtype=float, label='Crude mortality rate')
        self.initialized = True
        return

    def step(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            if self.product is not None:
                self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            if self.product is not None:
                self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][self.ti] = newly_treated
        self.results['n_treated'][self.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        cleared_uids = under_treatment & ~sim.people.typhoid.statesdict['infectiousness']
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time-related states
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1

            # Update results
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new infected agents
        and those already under treatment.
        """
        if callable(self.eligibility_fn):
            eligible_uids = self.eligibility_fn(sim)
        else:
            # Default eligibility: all infected agents
            infected_uids = sim.people.typhoid.statesdict['infected'].uids
            eligible_uids = infected_uids

        # Separate new treatments and ongoing treatments
        new_patients = eligible_uids.intersect(~self.treated)
        under_treatment = eligible_uids.intersect(self.treated)

        return new_patients, under_treatment


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction in shedding by reducing an agent's infectiousness level.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            multiplier=0.5
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.rel_sus[uids] *= 1 - self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Reduction in infectiousness. This product is applied to infected agents and results
    in a gradual reduction in shedding by decreasing an agent's infectiousness level.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            clearence_rate=0.2  # Fraction of infectiousness cleared per day
        )
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # Estimate how many CFUs are cleared in one timestep
        decay_factor = self.pars.clearence_rate / day2year * sim.dt
        cleared = sim.people.typhoid.infectiousness[uids] * decay_factor
        sim.people.typhoid.infectiousness[uids] -= cleared
        sim.people.typhoid.infectiousness[uids] = np.clip(sim.people.typhoid.infectiousness[uids], 0.0, None)
        return


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(
            efficacy=1.0
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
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
        efficacy (float): efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): whether the vaccine is leaky or all-or-nothing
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
            vaccine_takes = ss.bernoulli(p=1 - self.pars.efficacy).rvs(n=uids)
            effective_uids = uids[vaccine_takes]
            people.typhoid.rel_sus[effective_uids] = 0.0
        return
