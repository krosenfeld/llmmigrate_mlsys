
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaigns that find eligible people) and also products.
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
# Interventions that are not treatments but change some of the agent properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']


# -- Treatments
class AcuteTreatment(ss.RoutineDelivery):
    """
    Treat acute (symptomatic) subjects.

    This treatment uses the "InfectiousnessRedux" product, resulting in an effective
    reduction or blocking in shedding by reducing an agent's infectiousness level.

    Mechanics:
    - Find acute agents who seek treatment today and are untreated.
    - Apply the infectiousness reduction product to these agents.
    - Track the number of treated agents.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(prob=prob, product=product, eligibility=eligibility, **kwargs)
        return

    def init_pre(self, sim):
        """ Initialize the treatment intervention """
        super().init_pre(sim)
        self.results += ss.Result('n_treated', shape=sim.t.npts, dtype=int, label='Number Treated')
        self.results += ss.Result('n_started_tr', shape=sim.t.npts, dtype=int, label='Number Started Treatment')
        self.initialized = True
        return

    def apply(self, sim):
        """ Apply the treatment to eligible agents """
        # Identify acute agents seeking treatment today
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)

        # Determine who receives treatment based on probability
        treated_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(treated_uids)

        if newly_treated:
            # Administer the infectiousness reduction product
            self.product.administer(sim.people, treated_uids)
            # Mark agents as treated
            self.treated[treated_uids] = True

        # Update results
        self.results['n_treated'][sim.ti] = newly_treated
        return treated_uids


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, affecting all types
    (prepatent, acute, subclinical, chronic).

    This intervention uses the "InfectiousnessClearance" product, which
    reduces an agent's infectiousness level at every timestep.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(product=product, eligibility=eligibility, **kwargs)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        """ Initialize the infection clearance intervention """
        super().init_pre(sim)
        self.results += ss.Result('n_treated', shape=sim.t.npts, dtype=int, label='Were Treated')
        self.results += ss.Result('n_started_tr', shape=sim.t.npts, dtype=int, label='Started Treatment')
        self.initialized = True
        return

    def apply(self, sim):
        """ Apply the intervention to both new and ongoing treatments """
        # Identify infected agents
        infected_uids = sim.people.typhoid.infected.uids

        # Identify agents already under treatment
        under_treatment = self.treated.uids & infected_uids

        # Identify new candidates for treatment
        new_candidates = infected_uids & ~self.treated

        # Administer treatment to new candidates
        if len(new_candidates):
            self.product.administer(sim.people, new_candidates)
            self.treated[new_candidates] = True

        # Administer treatment to agents already under treatment
        if len(under_treatment):
            self.product.administer(sim.people, under_treatment)

        # Update results
        newly_treated = len(new_candidates)
        all_treated = newly_treated + len(under_treatment)
        self.results['n_started_tr'][sim.t.i] = newly_treated
        self.results['n_treated'][sim.t.i] = all_treated

        # Check and clear infectiousness if necessary
        treated = ss.uids.cat(new_candidates, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time-related states
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                         "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Update recovered state
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.t.ti
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.t.ti + 1

            # Update disease results
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep, including new and ongoing patients.
        """
        # Identify infected agents
        infected_uids = sim.people.typhoid.infected.uids

        # Identify agents already under treatment
        under_treatment = self.treated.uids & infected_uids

        # Identify new candidates for treatment
        new_candidates = infected_uids & ~self.treated

        return new_candidates, under_treatment


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Product that reduces an agent's infectiousness.

    This product is applied to acute cases only and results in a reduction
    or blocking in shedding by modifying the 'infectiousness' attribute.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(multiplier=0.5, **kwargs)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """ Apply the reduction in infectiousness to specified agents """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Product that clears an agent's infectiousness over time.

    This product is applied to agents under treatment and results in a continuous
    reduction of their infectiousness level.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(clearance_rate=0.2, **kwargs)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        """ Initialize any properties before the simulation run """
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, people, uids):
        """
        Apply clearance by reducing the infectiousness based on the clearance rate
        and the timestep duration.
        """
        # Calculate the reduction in infectiousness
        clearance = people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        people.typhoid.infectiousness[uids] -= clearance
        return


class BlockingVaccine(ss.Product):
    """
    Vaccine product that blocks the acquisition of infection.

    This vaccine modifies the 'susceptibility' attribute of agents, reducing
    their probability of acquiring the infection upon exposure.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(efficacy=1.0, **kwargs)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine by adjusting the 'rel_sus' (relative susceptibility)
        attribute based on the vaccine's efficacy.
        """
        people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        return


class TyphoidVaccine(ss.RoutineDelivery):
    """
    Typhoid vaccine intervention with waning immunity.

    This intervention administers vaccines to eligible agents based on specified
    probabilities and handles the waning of vaccine-induced immunity over time.
    """

    def __init__(self, prob=1.0, booster_prob=0.0, dose_interval=None, label=None,
                 age_pars=None, **kwargs):
        super().__init__(prob=prob, label=label, **kwargs)
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # Interval in years between dose and booster
        self.age_pars = ss.Pars(age_pars)
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)  # Time of vaccination
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)  # Age at vaccination
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)  # Time until booster
        self.n_doses = ss.FloatArr('n_doses', default=0)
        return

    def init_pre(self, sim):
        """ Initialize the vaccination intervention """
        super().init_pre(sim)
        self.results += ss.Result('immunity', shape=(sim.t.npts, sim.pars.n_agents),
                                  dtype=float, label='Acquired Immunity')  # Track immunity levels
        self.initialized = True
        return

    def age_eligibility(self, sim):
        """ Determine eligibility based on age parameters """
        is_eligible = (sim.people.age >= self.age_pars.min_age) & \
                      (sim.people.age < self.age_pars.max_age)
        return is_eligible

    def get_eligible(self, sim):
        """
        Get candidates for vaccination, including new and ongoing treatments.
        """
        # Identify susceptible agents eligible for vaccination
        eligible_uids = self.check_eligibility(sim) & ~self.vaccinated

        return eligible_uids

    def apply(self, sim):
        """ Apply vaccine doses to eligible agents """
        # Identify agents eligible for a booster dose
        booster_eligible = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)

        # Administer booster doses based on booster probability
        if self.booster_prob > 0.0:
            self.coverage_dist.set(p=self.booster_prob)
            booster_uids = self.coverage_dist.filter(booster_eligible)
            if len(booster_uids):
                self.product.administer(sim.people, booster_uids)
                self.vaccinated[booster_uids] = True
                self.t_to_booster[booster_uids] = np.inf  # Reset booster timer
                self.n_doses[booster_uids] += 1

        # Administer initial vaccine doses
        super().apply(sim)  # Handles initial vaccination

        # Update vaccination details
        newly_vaccinated = self.vaccinated.uids.intersect(self.coverage_dist.filter(self.check_eligibility(sim)))
        if len(newly_vaccinated):
            self.t_vaccinated[newly_vaccinated] = sim.t.ti
            self.a_vaccinated[newly_vaccinated] = sim.people.age[newly_vaccinated]
            self.n_doses[newly_vaccinated] = 1
            if self.dose_interval:
                self.t_to_booster[newly_vaccinated] = self.dose_interval

        # Update acquired immunity
        self.update_acquired_immunity(sim, self.vaccinated.uids)

        # Track immunity if in debug mode
        if self.debug:
            self.results["immunity"][sim.t.i, :] = sim.diseases.typhoid.immunity_acquired[:]

        return self.vaccinated.uids

    def update_acquired_immunity(self, sim, uids):
        """
        Update the acquired immunity for vaccinated agents, considering waning.
        """
        # Calculate immunity based on vaccination time and dose intervals
        for uid in uids:
            if self.n_doses[uid] == 1:
                # Initial vaccination immunity logic
                sim.diseases.typhoid.rel_sus[uid] *= (1.0 - sim.diseases.typhoid.immunity_acquired[uid])
            elif self.n_doses[uid] > 1:
                # Booster dose immunity logic
                sim.diseases.typhoid.rel_sus[uid] *= (1.0 - sim.diseases.typhoid.immunity_acquired[uid])
        return
