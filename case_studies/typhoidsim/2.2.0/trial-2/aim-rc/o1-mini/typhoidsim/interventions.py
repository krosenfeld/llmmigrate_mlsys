
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaign that finds eligible people) and also products.
"""
import numpy as np

import sciris as sc
import starsim as ss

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
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This intervention uses the "infectiousness_redux" product, which results in an effective reduction or blocking
    in shedding by reducing an agent's infectiousness level.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, **kwargs)
        self.prob_t = sc.promotetoarray(prob)   # Probability of being treated
        self.eligibility = eligibility
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.treated = ss.BoolArr('treated')
        # Initialize results
        self.results += ss.Result(name='n_treated', dtype=int, shape=None, label='Number Treated', scale=True)
        return

    def step(self):
        """
        Perform the treatment step: identify eligible agents and treat them based on probability.
        """
        sim = self.sim
        new_candidates = self.get_eligible(sim)
        if len(new_candidates):
            treated_flags = self.coverage_dist.rvs(len(new_candidates))
            receive_uids = new_candidates[treated_flags == 1]
            newly_treated = len(receive_uids)
            if newly_treated:
                self.product.administer(sim.people, receive_uids)
                self.treated[receive_uids] = True
            self.results['n_treated'][sim.ti] = newly_treated
        else:
            self.results['n_treated'][sim.ti] = 0
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients and old patients.
        """
        # Agents in acute stage seeking treatment today
        acute_agents = sim.people.states['acute'].uids
        seeking_treatment = (sim.people.states['ti_seek_trtmnt'] == sim.t.now('step')).uids
        new_candidates = acute_agents.intersect(seeking_treatment)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, including all types (prepatent, acute, subclinical, chronic).

    This intervention uses the "infectiousness_clearance" product, which results in an effective reduction
    or blocking in shedding by reducing an agent's infectiousness level at every timestep.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(product=product, **kwargs)
        self.eligibility = eligibility
        self.treated = ss.BoolArr('treated')
        # Initialize results
        self.results += ss.Result(name='n_treated', dtype=int, shape=None, label='Number Treated', scale=True)
        self.results += ss.Result(name='n_started_tr', dtype=int, shape=None, label='Number Started Treatment', scale=True)
        return

    def step(self):
        """
        Perform the infection clearance step: identify eligible agents and treat them.
        """
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim.people, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim.people, under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect(sim.people.states['infectiousness'] < 0)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.states['infectiousness'][cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.states[state][cleared_uids] = False

            # Reset time-related states
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.states[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.states["recovered"][cleared_uids] = True
            sim.people.states["ti_recovered"][cleared_uids] = sim.t.now('step')
            sim.people.states["ti_susceptible"][cleared_uids] = sim.t.now('step') + 1
            # Update results
            sim.people.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients and old patients.
        """
        # Agents are infected
        infected_uids = sim.people.states['infected'].uids

        # Those who are under treatment
        under_treatment = self.treated.uids
        untreated = ~self.treated.uids

        # Still infected and under treatment
        old_patients = infected_uids.intersect(under_treatment)
        # Infected and not under treatment
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Base class for diagnostics.

    Args:
         prob_t                (float/array)       : probability of eligible people being selected to receive a test
         prob_tp               (float/array)       : probability of tested people who are infected receiving a positive diagnosis (true positive)
         eligibility           (inds/callable)     : indices OR callable that returns inds
         eligibility_kwargs    (dict)              : keyword arguments passed to eligibility() if eligibility is callable with signature eligibility(sim, **eligibility_kwargs)
         kwargs                (dict)              : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(product=None, **kwargs)  # Product is handled via administer
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Probability of testing positive given infection
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder
        self.test_dist = ss.bernoulli(p=0)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        # Initialize results
        self.results += ss.Result(name='new_positive', dtype=int, shape=None, label='New Positive')
        self.results += ss.Result(name='new_tested', dtype=int, shape=None, label='New Tested')
        self.results += ss.Result(name='positivity', dtype=float, shape=None, label='Positivity')
        return

    def step(self):
        """
        Perform the testing step: identify eligible agents, test them, and record results.
        """
        sim = self.sim
        # Identify eligible agents
        eligible_uids = self.get_eligibility(sim)

        if len(eligible_uids):
            # Determine who gets tested
            self.coverage_dist.set(p=self.prob_t[sim.ti])
            tested_flags = self.coverage_dist.rvs(len(eligible_uids))
            receive_uids = eligible_uids[tested_flags == 1]
            newly_tested = len(receive_uids)
            if newly_tested:
                self.tested[receive_uids] = True
                self.ti_tested[receive_uids] = sim.t.now('step')

                # Determine which tested agents are truly positive
                infected_uids = sim.people.states['infected'].uids
                are_pos_uids = receive_uids.intersect(infected_uids)
                self.test_dist.set(p=self.prob_tp[sim.ti])
                positive_flags = self.test_dist.rvs(len(are_pos_uids))
                tested_pos_uids = are_pos_uids[positive_flags == 1]

                # Record positive results
                self.positive[tested_pos_uids] = True
                self.ti_positive[tested_pos_uids] = sim.t.now('step')

                # Update results
                self.results['new_tested'][sim.ti] = newly_tested
                self.results['new_positive'][sim.ti] = len(tested_pos_uids)
                self.results['positivity'][sim.ti] = sc.safedivide(len(tested_pos_uids), newly_tested)
        else:
            self.results['new_tested'][sim.ti] = 0
            self.results['new_positive'][sim.ti] = 0
            self.results['positivity'][sim.ti] = 0.0
        return

    def get_eligibility(self, sim):
        """
        Get eligible agents for testing.
        """
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                eligible_uids = self.eligibility(sim, **self.eligibility_kwargs)
            else:
                eligible_uids = self.eligibility(sim)
        else:
            eligible_uids = self.eligibility or sim.people.all_alive.uids
        return eligible_uids

    def check_still_positive(self, sim):
        """
        Reset positive tests if the agent is no longer infected.
        """
        infected_uids = ~sim.people.states['infected'].uids
        self.positive[infected_uids] = False
        return


# -- Environmental interventions
class SheddingReduction(ss.Intervention):
    """
    Reduction in shedding into the environment.
    This intervention uses a product that reduces the shedding rate of targeted agents.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob_t=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.reduced_shedding = ss.FloatArr('reduced_shedding', default=1.0)
        # Initialize results
        self.results += ss.Result(name='n_shedding_reduced', dtype=int, shape=None, label='Number Shedding Reduced')
        return

    def step(self):
        """
        Perform shedding reduction: identify eligible agents and apply shedding reduction product.
        """
        sim = self.sim
        eligible_uids = self.get_eligibility(sim)
        if len(eligible_uids):
            treated_flags = self.coverage_dist.rvs(len(eligible_uids))
            receive_uids = eligible_uids[treated_flags == 1]
            n_reduced = len(receive_uids)
            if n_reduced:
                self.product.administer(sim.people, receive_uids)
                # Assume the product modifies 'shedding_rate' state
            self.results['n_shedding_reduced'][sim.ti] = n_reduced
        else:
            self.results['n_shedding_reduced'][sim.ti] = 0
        return

    def get_eligibility(self, sim):
        """
        Get eligible agents for shedding reduction.
        """
        # Define eligibility criteria; for example, agents with environmental shedding
        shedding_agents = sim.people.states['shedding'].uids
        return shedding_agents


class EnvironmentalCleanup(ss.Intervention):
    """
    Clean up the environment, reducing environmental contamination.
    This intervention uses a product that directly reduces environmental CFU concentrations.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob_t=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.cleaned = ss.BoolArr('cleaned', default=False)
        # Initialize results
        self.results += ss.Result(name='n_cleaned', dtype=int, shape=None, label='Number Cleaned')
        return

    def step(self):
        """
        Perform environmental cleanup: identify eligible agents and apply cleanup product.
        """
        sim = self.sim
        eligible_uids = self.get_eligibility(sim)
        if len(eligible_uids):
            treated_flags = self.coverage_dist.rvs(len(eligible_uids))
            receive_uids = eligible_uids[treated_flags == 1]
            n_cleaned = len(receive_uids)
            if n_cleaned:
                self.product.administer(sim.people, receive_uids)
                self.cleaned[receive_uids] = True
            self.results['n_cleaned'][sim.ti] = n_cleaned
        else:
            self.results['n_cleaned'][sim.ti] = 0
        return

    def get_eligibility(self, sim):
        """
        Get eligible agents for environmental cleanup.
        """
        # Define eligibility criteria; for example, agents with environmental shedding
        shedding_agents = sim.people.states['shedding'].uids
        return shedding_agents


# -- Behavior change intervention
class BehavioralChange(ss.Intervention):
    """
    Simulates reduction in exposure amount due to behavioral changes (e.g., handwashing, improved hygiene).
    This intervention modifies agents' relative susceptibility and transmissibility.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(product=product, prob_t=prob, eligibility=eligibility, **kwargs)
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.behaved = ss.BoolArr('behaved', default=False)
        # Initialize results
        self.results += ss.Result(name='n_behaviors_changed', dtype=int, shape=None, label='Number Behaviors Changed')
        return

    def step(self):
        """
        Perform behavioral change: identify eligible agents and apply behavior change product.
        """
        sim = self.sim
        eligible_uids = self.get_eligibility(sim)
        if len(eligible_uids):
            treated_flags = self.coverage_dist.rvs(len(eligible_uids))
            receive_uids = eligible_uids[treated_flags == 1]
            n_changed = len(receive_uids)
            if n_changed:
                self.product.administer(sim.people, receive_uids)
                self.behaved[receive_uids] = True
            self.results['n_behaviors_changed'][sim.ti] = n_changed
        else:
            self.results['n_behaviors_changed'][sim.ti] = 0
        return

    def get_eligibility(self, sim):
        """
        Get eligible agents for behavioral change.
        """
        # Define eligibility criteria; for example, agents who are active and not yet behaved
        active_agents = sim.people.states['active'].uids
        not_behaved = ~self.behaved.uids
        eligible_uids = active_agents.intersect(not_behaved)
        return eligible_uids


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # Assume 'shedding_rate' is a state in people.typhoid
        people.typhoid.states['shedding_rate'][uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Clearance in infectiousness. This product is applied to reduce the amount 
    of shedding every timestep.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.default_pars(clearance_rate=0.2)  # Fraction of shedding cleared per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # Estimate how much shedding is cleared in one timestep
        shedding = people.typhoid.states['shedding_rate'][uids]
        clearance = shedding * (self.pars.clearance_rate / day2year) * self.sim.t.dt
        people.typhoid.states['shedding_rate'][uids] -= clearance
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility' state (typhoid.immunity). If the susceptibility is 0, then
    the agent can't acquire an infection; if it's 1.0, they are fully susceptible.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # Modify susceptibility based on efficacy and existing immunity
        people.typhoid.states['susceptibility'][uids] -= self.pars.efficacy * people.typhoid.states['immunity'][uids]
        return


class TyphoidVaccine(ss.Vx):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky", in which everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter)
    each time they are exposed to an infection. The alternative (leaky=False) is
    that the efficacy is the probability that the vaccine "takes", in which case
    that person is 100% protected (and the remaining people are 0% protected).

    Args:
        efficacy (float): efficacy of the vaccine (0<=efficacy<=1)
        leaky (bool): whether the vaccine is leaky or all-or-nothing
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.states['rel_sus'][uids] *= (1 - self.pars.efficacy)
        else:
            # All-or-nothing: with probability efficacy, set rel_sus to 0, else keep it unchanged
            take_vaccine = ss.bernoulli(p=self.pars.efficacy).filter(uids)
            people.typhoid.states['rel_sus'][take_vaccine] = 0.0
        return
