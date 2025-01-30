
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

    This intervention uses the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level.
    
    Mechanics:
    - Find eligible acute agents seeking treatment today.
    - Apply the product to those who accept treatment.
    - Update the treated status and log the results.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.product = product  # ss.Product instance
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.coverage_dist = ss.bernoulli(p=self.prob)
        # Define results
        self.define_results(
            ss.Result(name='n_treated', label='Number Treated', dtype=int, scale=True)
        )
        # Initialize state arrays
        self.define_state('treated', dtype='bool', default=False, label='Treated Status')
        return
    
    def step(self):
        """
        Apply treatment to eligible acute subjects.
        """
        sim = self.sim
        # Find eligible agents
        new_candidates = self.get_eligible(sim)
        # Determine who accepts treatment
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            # Administer the product to treated agents
            self.product.administer(sim.people, receive_uids)
            # Update treated status
            self.treated[receive_uids] = True
        # Log the number treated
        self.results['n_treated'][sim.t.ti] = newly_treated
        return
    
    def get_eligible(self, sim):
        """
        Identify eligible acute agents who seek treatment today.
        """
        typhoid = sim.diseases.typhoid
        acute_uids = typhoid.acute.uids
        seeks_treatment = typhoid.ti_seek_trtmnt == sim.t.ti
        seeks_treatment_uids = typhoid.ti_seek_trtmnt.filter(seeks_treatment)
        new_candidates = acute_uids.intersect(seeks_treatment_uids)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)
    
    Mechanics:
    - Identify all infected agents.
    - Apply the "infectiousness_clearence" product to clear their infections.
    - Update states and log the results.
    """
    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.product = product  # ss.Product instance
        self.eligibility = eligibility
        # Define results
        self.define_results(
            ss.Result(name='n_treated', label='Number Treated', dtype=int, scale=True),
            ss.Result(name='n_started_tr', label='Started Treatment', dtype=int, scale=True)
        )
        # Initialize state arrays
        self.define_state('treated', dtype='bool', default=False, label='Treated Status')
        return
    
    def step(self):
        """
        Clear infections for eligible individuals.
        """
        sim = self.sim
        # Get eligible agents (new and under treatment)
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)
        
        if newly_treated:
            # Administer the product to new patients
            self.product.administer(sim.diseases.typhoid, new_patients)
            # Update treated status
            self.treated[new_patients] = True
        
        if under_treatment:
            # Administer the product to agents already under treatment
            self.product.administer(sim.diseases.typhoid, under_treatment)
        
        # Log the results
        self.results['n_started_tr'][sim.t.ti] = newly_treated
        self.results['n_treated'][sim.t.ti] = all_treated
        
        # Identify agents whose infectiousness has been cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.diseases.typhoid.infectiousness < 0).uids)
        if cleared_uids:
            # Reset infectiousness
            sim.diseases.typhoid.infectiousness[cleared_uids] = 0.0
            # Reset infected states
            typhoid = sim.diseases.typhoid
            typhoid.prepatent[cleared_uids] = False
            typhoid.acute[cleared_uids] = False
            typhoid.subclinical[cleared_uids] = False
            typhoid.chronic[cleared_uids] = False
            # Reset time-related states
            typhoid.ti_prepatent[cleared_uids] = np.nan
            typhoid.ti_acute[cleared_uids] = np.nan
            typhoid.ti_seek_trtmnt[cleared_uids] = np.nan
            typhoid.ti_subclinical[cleared_uids] = np.nan
            typhoid.ti_chronic[cleared_uids] = np.nan
            # Set recovered state
            typhoid.recovered[cleared_uids] = True
            typhoid.ti_recovered[cleared_uids] = sim.t.now('year')
            typhoid.ti_susceptible[cleared_uids] = sim.t.now('year') + 1
            # Update disease results
            typhoid.update_results()
        
        return
    
    def get_eligible(self, sim):
        """
        Identify eligible agents eligible for treatment.
        """
        typhoid = sim.diseases.typhoid
        infected_uids = typhoid.infected.uids
        under_treatment = typhoid.treated.uids
        untreated = ~typhoid.treated.uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


class WASH(ss.Intervention):
    """
    An environmental intervention targeting specific factors in transmission.
    It can impact:
     - Shedding into the contagion population
     - CFU dose
     - Frequency of exposures
    
    Efficacy is modeled as a multiplier on the targeted factor.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # Temporal pattern of efficacy
        self.define_results(
            ss.Result(name='efficacy', label='Efficacy', dtype=float, scale=False),
            ss.Result(name='effective_value', label='Effective Value', dtype=float, scale=False)
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        # Define target attribute path and baseline
        self.target_attr_path = self.target_attr_path or ['gen_mod', 'environmental', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return
    
    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            self.time = self.time[1:]
            efficacy = self.efficacy_pattern(current_time)
            effective_value = (1.0 - efficacy) * self.target_baseline
            # Update the target attribute in the simulation
            self._set_target_val_par(sim, effective_value)
            # Log the results
            self.results['efficacy'][sim.t.ti] = efficacy
            self.results['effective_value'][sim.t.ti] = effective_value
        return
    
    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    
# -- Diagnostics
class base_test(ss.Intervention):
    """
    Base class for diagnostic interventions.

    It defines the probability of testing eligible individuals and the probability
    of receiving a positive diagnosis if tested.

    Args:
        prob_t (float or array): Probability of eligible individuals being tested.
        prob_tp (float or array): Probability of a positive test given testing.
        eligibility (inds or callable): Criteria for eligibility.
        eligibility_kwargs (dict): Additional arguments for eligibility callable.
        **kwargs: Additional parameters passed to `ss.Intervention`.
    """
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Probability of testing positive given tested
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        # Define state arrays
        self.define_state('tested', dtype='bool', default=False, label='Tested Status')
        self.define_state('positive', dtype='bool', default=False, label='Positive Test Status')
        # Define results
        self.define_results(
            ss.Result(name='new_tested', label='New Tested', dtype=int, scale=True),
            ss.Result(name='new_positive', label='New Positive', dtype=int, scale=True),
            ss.Result(name='positivity', label='Positivity Rate', dtype=float, scale=False)
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialize_states(sim)
        return
    
    def initialize_states(self, sim):
        """
        Initialize or link state arrays.
        """
        # Link to existing people states or initialize new ones
        self.tested = sim.people.statesdict.get('tested', self.tested)
        self.positive = sim.people.statesdict.get('positive', self.positive)
        return
    
    def step(self):
        """
        Apply the diagnostic intervention.
        """
        sim = self.sim
        # Reset positivity for non-infected individuals
        self.check_still_positive(sim)
        
        # Determine eligible agents
        eligible_uids = self._eligibility(sim)
        # Determine who gets tested
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        
        # Determine who tests positive
        infected_uids = sim.diseases.typhoid.infected.uids
        are_pos_uids = tested_uids.intersect(infected_uids)
        self.test_dist.set(p=self.prob_tp)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        
        # Update states
        if len(tested_uids):
            self.tested[tested_uids] = True
            self.ti_tested[tested_uids] = sim.t.ti
        if len(tested_pos_uids):
            self.positive[tested_pos_uids] = True
            self.ti_positive[tested_pos_uids] = sim.t.ti
        
        # Log the results
        self.results['new_tested'][sim.t.ti] = len(tested_uids)
        self.results['new_positive'][sim.t.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.t.ti] = sc.safedivide(len(tested_pos_uids), len(tested_uids))
        return tested_uids
    
    def check_still_positive(self, sim):
        """
        Reset positive status if no longer infected.
        """
        cleared_uids = self.positive.uids.intersect(~sim.diseases.typhoid.infected.uids)
        if len(cleared_uids):
            self.positive[cleared_uids] = False
        return
    
    def _eligibility(self, sim):
        """
        Determine eligibility based on criteria.
        """
        if callable(self.eligibility):
            return self.eligibility(sim, **(self.eligibility_kwargs or {}))
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            raise TypeError('Eligibility must be a callable or ss.uids instance.')
    

# -- Environmental interventions
class shedding_reduction(ss.Intervention):
    """
    Reduces the shedding rate of treated individuals.

    This intervention uses the "infectiousness_redux" product to reduce an
    individual's infectiousness, thereby reducing the shedding into the environment.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.product = ss.infectiousness_redux()
        self.define_results(
            ss.Result(name='n_shedding_reduced', label='Shedding Reduced', dtype=int, scale=True)
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_state('shed_reduced', dtype='bool', default=False, label='Shedding Reduced Status')
        return
    
    def step(self):
        """
        Apply shedding reduction to eligible agents.
        """
        sim = self.sim
        # Identify eligible agents (e.g., treated acute cases)
        shed_reducible = sim.diseases.typhoid.acute.uids.intersect(sim.diseases.typhoid.treated.uids)
        # Apply the product
        if len(shed_reducible):
            self.product.administer(sim.people, shed_reducible)
            self.shed_reduced[shed_reducible] = True
        # Log the results
        self.results['n_shedding_reduced'][sim.t.ti] = len(shed_reducible)
        return


class environmental_cleanup(ss.Intervention):
    """
    Cleans up the environment to reduce contamination.

    This intervention directly modifies environmental attributes to reduce
    CFUs, simulating sanitation improvements like sewage treatment.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.define_results(
            ss.Result(name='n_cleanup_actions', label='Cleanup Actions', dtype=int, scale=True)
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        # Define target attribute path
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        return
    
    def step(self):
        """
        Apply environmental cleanup by reducing CFUs based on efficacy.
        """
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            self.time = self.time[1:]
            efficacy = self.efficacy_pattern(current_time)
            effective_cfu = (1.0 - efficacy) * self.target_baseline
            # Update the environmental CFU concentration
            self._set_target_val_par(sim, effective_cfu)
            # Log the results
            self.results['efficacy'][sim.t.ti] = efficacy
            self.results['effective_value'][sim.t.ti] = effective_cfu
            self.results['n_cleanup_actions'][sim.t.ti] = 1  # Assuming one cleanup action per step
        return
    
    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    
class behavioral_change(ss.Intervention):
    """
    Simulates behavioral changes that reduce exposure or improve hygiene.

    Efficacy is modeled as a multiplier on susceptibility and/or transmission rates.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.define_results(
            ss.Result(name='efficacy_sus', label='Susceptibility Reduction', dtype=float, scale=False),
            ss.Result(name='efficacy_trans', label='Transmission Reduction', dtype=float, scale=False)
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        # Define target attribute paths
        self.target_sus_path = ['diseases', 'typhoid', 'pars', 'transmission', 'susceptibility']
        self.target_trans_path = ['diseases', 'typhoid', 'pars', 'transmission', 'transmission_rate']
        # Define baseline values
        self.target_sus_baseline = self._get_target_baseline(sim, self.target_sus_path)
        self.target_trans_baseline = self._get_target_baseline(sim, self.target_trans_path)
        return
    
    def step(self):
        """
        Apply behavioral changes by reducing susceptibility and transmission rates.
        """
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            current_time = self.time[0]
            self.time = self.time[1:]
            efficacy_sus, efficacy_trans = self.efficacy_pattern(current_time)
            # Update susceptibility
            effective_sus = (1.0 - efficacy_sus) * self.target_sus_baseline
            self._set_target_val_par(sim, self.target_sus_path, effective_sus)
            # Update transmission rate
            effective_trans = (1.0 - efficacy_trans) * self.target_trans_baseline
            self._set_target_val_par(sim, self.target_trans_path, effective_trans)
            # Log the results
            self.results['efficacy_sus'][sim.t.ti] = efficacy_sus
            self.results['efficacy_trans'][sim.t.ti] = efficacy_trans
        return
    
    def _get_target_baseline(self, sim, path):
        attr = sim
        for attr_name in path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_val_par(self, sim, path, val):
        attr = sim
        for attr_name in path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = path[-1]
        setattr(attr, target_attr, val)
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness. Applied to treated acute cases.
    
    This product reduces an individual's infectiousness by a specified multiplier.
    """
    def __init__(self, multiplier=0.5, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            multiplier = 0.5  # Multiplicative reduction in infectiousness
        )
        return
    
    def administer(self, people, uids):
        """
        Apply the infectiousness reduction to specified agents.
        """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Clears an individual's infectiousness by reducing CFUs over time.
    
    This product models the gradual clearance of infectiousness.
    """
    def __init__(self, clearence_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            clearence_rate = 0.2  # Fraction of infectiousness cleared per day
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return
    
    def administer(self, sim, uids):
        """
        Apply infectiousness clearance to specified agents.
        """
        typhoid = sim.diseases.typhoid
        # Calculate clearance
        clearence = typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.dt
        typhoid.infectiousness[uids] -= clearence
        return


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that affects the probability of infection after exposure,
    by modifying the 'susceptibility level' state.
    
    If the immunity level is 0, the agent cannot acquire an infection.
    If the level is 1.0, the agent can acquire the infection.
    """
    def __init__(self, efficacy=1.0, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            efficacy = 1.0  # Efficacy multiplier
        )
        return
    
    def administer(self, people, uids):
        """
        Apply the vaccine to the specified agents.
        """
        people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        return


class typhoid_vaccine(ss.Vx):
    """
    Creates a Typhoid-specific vaccine intervention with waning immunity.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): If True, the vaccine provides partial protection (leaky).
                      If False, the vaccine provides full protection upon successful vaccination.
    """
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            efficacy = 0.9,
            leaky = True
        )
        return
    
    def administer(self, people, uids):
        """
        Apply the vaccine to the specified agents.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # Each agent has a probability of being fully protected
            protected = ss.rand.uids(len(uids)) < self.pars.efficacy
            people.typhoid.rel_sus[uids[protected]] = 0.0
        return
