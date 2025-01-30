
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
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This intervention uses the "InfectiousnessRedux" product, which results in an effective
    reduction or blocking in shedding by reducing an agent's infectiousness level.

    Mechanics:
    1. Identify acute agents who seek treatment today.
    2. Determine who receives treatment based on probability.
    3. Apply the "InfectiousnessRedux" product to treated agents.
    4. Log the number of treated agents.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product if product else ss.InfectiousnessRedux(multiplier=0.5)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        # Define results
        self.results += ss.Result(name='n_treated', dtype=int, scale=True, label='Number Treated')
        self.results += ss.Result(name='n_started_tr', dtype=int, scale=True, label='Number Started Treatment')
        return

    def step_state(self):
        """ Perform the treatment application during the simulation step """
        sim = self.sim
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.rvs(n=len(new_candidates)) * new_candidates
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            sim.people.typhoid.treated[receive_uids] = True
        # Update Results
        self.results['n_treated'][sim.ti] = newly_treated
        self.results['n_started_tr'][sim.ti] = newly_treated  # Assuming started treatment equals treated for simplicity
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep.
        Includes new acute agents who seek treatment today.
        """
        if callable(self.eligibility):
            eligible_uids = self.eligibility(sim)
        else:
            # Default eligibility: acute agents who are untreated and seek treatment today
            acute_uids = sim.people.typhoid.acute.uids
            seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
            eligible_uids = acute_uids.intersect(seeks_treatment)
        return eligible_uids


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection.
    Clears all Typhoid infection types: prepatent, acute, subclinical, chronic.

    Uses the "InfectiousnessClearance" product to reduce an agent's infectiousness level
    at every timestep.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self.product = product if product else ss.InfectiousnessClearance(clearence_rate=0.2)
        # Define results
        self.results += ss.Result(name='n_treated', dtype=int, scale=True, label='Number Treated')
        self.results += ss.Result(name='n_started_tr', dtype=int, scale=True, label='Number Started Treatment')
        return

    def step_state(self):
        """ Apply infection clearance during the simulation step """
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            sim.people.typhoid.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim, under_treatment)

        # Update Results
        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Reset infectiousness if cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            # Reset times
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical",
                          "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            # Set recovered
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.ti
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.ti + 1
            # Update disease results
            sim.diseases.typhoid.update_results()
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep.
        Includes all infected agents and those already under treatment.
        """
        if callable(self.eligibility):
            eligible_uids = self.eligibility(sim)
        else:
            # Default eligibility: all infected agents
            infected_uids = sim.people.typhoid.infected.uids
            eligible_uids = infected_uids
        # Identify new and ongoing treatments
        new_patients = eligible_uids  # Assuming treatment applies to all eligible
        under_treatment = sim.people.typhoid.treated.uids
        return new_patients, under_treatment


# -- Environmental interventions
class SheddingReduction(ss.Intervention):
    """
    Reduce the amount of shedding by treated individuals, decreasing their shedding_rate.
    """
    def __init__(self, efficacy=0.5, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.InfectiousnessRedux(multiplier=1.0 - efficacy)
        # Define results
        self.results += ss.Result(name='efficacy', dtype=float, scale=False, label='Efficacy')
        return

    def step_state(self):
        """ Apply shedding reduction during the simulation step """
        sim = self.sim
        treated_uids = sim.people.typhoid.treated.uids
        if len(treated_uids):
            self.product.administer(sim.people, treated_uids)
            # Log efficacy
            self.results['efficacy'][sim.ti] = 1.0 - self.product.pars.multiplier
        return


class EnvironmentalCleanup(ss.Intervention):
    """
    Perform environmental cleanup to remove Typhoid bacteria from the environment.
    Reduces cfu_conc in the environmental pool by a specified efficacy.
    """
    def __init__(self, efficacy=0.3, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.EnvironmentalCleanup(efficacy=efficacy)
        # Define results
        self.results += ss.Result(name='efficacy', dtype=float, scale=False, label='Cleanup Efficacy')
        return
    
    def step_state(self):
        """ Apply environmental cleanup during the simulation step """
        sim = self.sim
        # Apply environmental cleanup
        self.product.administer(sim.people, None)
        # Log efficacy
        self.results['efficacy'][sim.ti] = self.product.pars.efficacy
        return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduce the frequency of exposure to environmental Typhoid bacteria.
    Modifies the exposure rate lambda in the transmission module.
    """
    def __init__(self, efficacy=0.4, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.EnvironmentalExposureReduction(efficacy=efficacy)
        # Define results
        self.results += ss.Result(name='efficacy', dtype=float, scale=False, label='Exposure Reduction Efficacy')
        return
    
    def step_state(self):
        """ Apply exposure reduction during the simulation step """
        sim = self.sim
        # Apply exposure reduction
        self.product.administer(sim.people, None)
        # Log efficacy
        self.results['efficacy'][sim.ti] = self.product.pars.efficacy
        return


class EnvironmentalSeasonality(ss.Intervention):
    """
    Introduce seasonal modulation to environmental exposures.
    Adjusts the dose based on a seasonal pattern.
    """
    def __init__(self, seasonal_pattern, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.EnvironmentalSeasonality(pattern=seasonal_pattern)
        # Define results
        self.results += ss.Result(name='seasonal_cfu', dtype=float, scale=False, label='Seasonal CFUs')
        return
    
    def step_state(self):
        """ Apply environmental seasonality during the simulation step """
        sim = self.sim
        # Apply seasonal modulation
        self.product.administer(sim.people, None)
        # Log seasonal CFUs added
        self.results['seasonal_cfu'][sim.ti] = self.product.pars.pattern(sim.ti)
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Modulate transmission as a trapezoidal function: ramp up to max, maintain, ramp down.
    Example: increase exposure during the rainy season.
    """
    def __init__(self, peak=lambda t: 1.0, ramp_up_duration=5, sustain_duration=10, ramp_down_duration=5, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.EnvironmentalTrapezoidalModulation(
            peak=peak,
            ramp_up_duration=ramp_up_duration,
            sustain_duration=sustain_duration,
            ramp_down_duration=ramp_down_duration
        )
        # Define results
        self.results += ss.Result(name='seasonal_effect', dtype=float, scale=False, label='Seasonal Transmission Effect')
        return
    
    def step_state(self):
        """ Apply trapezoidal modulation during the simulation step """
        sim = self.sim
        # Apply trapezoidal modulation
        self.product.administer(sim.people, None)
        # Log the seasonal effect
        self.results['seasonal_effect'][sim.ti] = self.product.pars.current_effect(sim.ti)
        return


class BehavioralChange(ss.Intervention):
    """
    Simulate a behavioral change that reduces relative susceptibility and/or transmissibility.
    """
    def __init__(self, efficacy=0.2, reduce_susceptibility=True, reduce_transmissibility=True, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.BehavioralChange(
            efficacy=efficacy,
            reduce_susceptibility=reduce_susceptibility,
            reduce_transmissibility=reduce_transmissibility
        )
        # Define results
        self.results += ss.Result(name='efficacy', dtype=float, scale=False, label='Behavioral Change Efficacy')
        return
    
    def step_state(self):
        """ Apply behavioral change during the simulation step """
        sim = self.sim
        # Apply behavioral change
        self.product.administer(sim.people, None)
        # Log efficacy
        self.results['efficacy'][sim.ti] = self.product.pars.efficacy
        return


#-- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. Applied to agents to reduce their shedding_rate.
    """
    
    def __init__(self, multiplier=0.5, **kwargs):
        super().__init__(**kwargs)
        self.pars.multiplier = multiplier
        return
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Clearance of infectiousness over time. Reduces an agent's infectiousness level
    at every timestep based on the clearance rate.
    """
    
    def __init__(self, clearence_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.pars.clearence_rate = clearence_rate  # Fraction of infectiousness cleared per day
        return
    
    def administer(self, sim, uids):
        # Estimate how much infectiousness is cleared in one timestep
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.t.dt
        sim.people.typhoid.infectiousness[uids] -= clearance
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection; if the level is 1.0, it can acquire the infection.
    """
    
    def __init__(self, efficacy=1.0, **kwargs):
        super().__init__(**kwargs)
        self.pars.efficacy = efficacy
        return
    
    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class TyphoidVaccine(ss.Product):
    """
    Create a vaccine product that affects the probability of infection.

    The vaccine can be either "leaky" (reduces susceptibility by a fixed proportion each exposure)
    or "all-or-nothing" (a probability of complete protection per dose).
    """
    
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        super().__init__(**kwargs)
        self.pars.efficacy = efficacy
        self.pars.leaky = leaky
        return
    
    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            protection = ss.bernoulli(p=self.pars.efficacy).rvs(n=len(uids))
            protected_uids = uids[protection]
            people.typhoid.rel_sus[protected_uids] = 0.0
        return
