
FILENAME: typhoidsim/interventions.py
'''python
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
__all__ = [
    'BaseTest',
    'AcuteTreatment',
    'InfectionClearence',
    'VaccinationWithWaning',
    'SheddingReduction',
    'EnvironmentalCleanup',
    'EnvironmentalExposureReduction',
    'EnvironmentalSeasonality',
    'EnvironmentalTrapezoidalModulation',
    'BehavioralChange'
]

# Products
__all__ += [
    'InfectiousnessRedux',
    'InfectiousnessClearence',
    'BlockingVaccine',
    'TyphoidVaccine'
]


# -- Diagnostics
class BaseTest(ss.Module):
    """
    Base class for diagnostic interventions.
    
    This class handles testing of eligible individuals and recording test results.
    
    Args:
        prob_t (float or array): Probability of eligible individuals being tested each timestep.
        prob_tp (float or array): Probability that a tested individual is truly positive.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        eligibility_kwargs (dict): Additional keyword arguments for the eligibility function.
        product (ss.Product): The diagnostic product to administer.
        **kwargs: Additional keyword arguments passed to ss.Module.
    """
    
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, product=None, **kwargs):
        super().__init__(name='base_test', **kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = sc.objdict(**(eligibility_kwargs or {}))
        self.product = product
        
        # Register distributions
        self.define_pars(
            prob_t_dist={'type': 'bernoulli', 'p': self.prob_t},
            prob_tp_dist={'type': 'bernoulli', 'p': self.prob_tp}
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Initialize distributions
        self.prob_t_dist = sim.dists[f'{self.name}_prob_t_dist'] = ss.bernoulli(p=self.prob_t)
        self.prob_tp_dist = sim.dists[f'{self.name}_prob_tp_dist'] = ss.bernoulli(p=self.prob_tp)
        
        # Define results
        self.results += ss.Result('new_positive', dtype=int, shape=sim.pars.npts, label='New Positive')
        self.results += ss.Result('new_tested', dtype=int, shape=sim.pars.npts, label='New Tested')
        self.results += ss.Result('positivity', dtype=float, shape=sim.pars.npts, label='Positivity')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform diagnostic testing for this timestep."""
        sim = self.sim
        
        # Determine eligible individuals
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['new_tested'][sim.t.ti] = 0
            self.results['new_positive'][sim.t.ti] = 0
            self.results['positivity'][sim.t.ti] = np.nan
            return
        
        # Determine who gets tested
        tested_flags = self.prob_t_dist.rvs(n=eligible_uids)
        tested_uids = eligible_uids[tested_flags]
        n_tested = len(tested_uids)
        
        # Determine test outcomes
        infected_uids = sim.people.typhoid.infected.uids
        infected_tested = tested_uids.intersect(infected_uids)
        positive_flags = self.prob_tp_dist.rvs(n=infected_tested)
        positive_uids = infected_tested[positive_flags]
        n_positive = len(positive_uids)
        
        # Apply diagnostic results
        if n_positive:
            self.product.administer(sim.people, positive_uids)
            sim.people.typhoid.positive[uids=positive_uids] = True
            sim.people.typhoid.ti_positive[uids=positive_uids] = sim.t.ti
    
        # Update results
        self.results['new_tested'][sim.t.ti] = n_tested
        self.results['new_positive'][sim.t.ti] = n_positive
        self.results['positivity'][sim.t.ti] = sc.safedivide(n_positive, n_tested)
        return
    
    def get_eligibile_uids(self, sim):
        """Determine eligible UIDs based on eligibility criteria."""
        if callable(self.eligibility):
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            raise ValueError('Eligibility must be a callable or a list of UIDs.')
    
    def check_still_positive(self, sim):
        """Reset positive flags for individuals no longer infected."""
        no_longer_infected = ~sim.people.typhoid.infected.uids
        sim.people.typhoid.positive[uids=no_longer_infected] = False
        sim.people.typhoid.ti_positive[uids=no_longer_infected] = np.nan
        return


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) Typhoid subjects.
    
    This intervention uses the "InfectiousnessRedux" product to reduce shedding.
    
    Args:
        prob (float or array): Probability of eligible individuals receiving treatment each timestep.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        product (ss.Product): The treatment product to administer.
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, prob=1.0, eligibility=None, product=None, **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, name='acute_treatment', **kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Register the coverage distribution
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.prob)
        
        # Define results
        self.results += ss.Result('n_treated', dtype=int, shape=sim.pars.npts, label='Number Treated')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform acute treatment for this timestep."""
        sim = self.sim
        
        # Determine eligible individuals
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['n_treated'][sim.t.ti] = 0
            return
        
        # Determine who receives treatment
        treated_flags = self.coverage_dist.rvs(n=eligible_uids)
        treated_uids = eligible_uids[treated_flags]
        n_treated = len(treated_uids)
        
        # Apply treatment
        if n_treated:
            self.product.administer(sim.people, treated_uids)
            # Optionally, update state if needed
            # e.g., sim.people.typhoid.treated[uids=treated_uids] = True
        
        # Update results
        self.results['n_treated'][sim.t.ti] = n_treated
        return
    
    def get_eligibile_uids(self, sim):
        """Determine eligible UIDs based on eligibility criteria."""
        if callable(self.eligibility):
            return self.eligibility(sim)
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            # Default eligibility: acute and seeking treatment today
            acute_uids = sim.people.typhoid.acute.uids
            seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.t.ti
            return acute_uids.intersect(seeks_treatment)


class InfectionClearence(ss.Intervention):
    """
    Clear an individual's Typhoid infection, affecting all infection stages.
    
    This intervention uses the "InfectiousnessClearence" product to reduce infectiousness.
    
    Args:
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        product (ss.Product): The treatment product to administer.
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, eligibility=None, product=None, **kwargs):
        super().__init__(eligibility=eligibility, product=product, name='infection_clearence', **kwargs)
        self.eligibility = eligibility
        self.product = product
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # No coverage distribution needed; always apply to eligible
        # Define results
        self.results += ss.Result('n_treated', dtype=int, shape=sim.pars.npts, label='Number Treated')
        self.results += ss.Result('n_started_tr', dtype=int, shape=sim.pars.npts, label='Number Started Treatment')
        
        self.initialized = True
        return
    
    def step(self):
        """Clear infections for eligible individuals."""
        sim = self.sim
        
        # Determine eligible individuals
        if callable(self.eligibility):
            eligible_uids = self.eligibility(sim, **self.eligibility_kwargs)
        elif isinstance(self.eligibility, ss.uids):
            eligible_uids = self.eligibility
        else:
            # Default eligibility: all infected individuals
            infected_uids = sim.people.typhoid.infected.uids
            eligible_uids = infected_uids
        
        n_new_treated = 0
        n_total_treated = 0
        
        if len(eligible_uids):
            # Apply treatment
            self.product.administer(sim, eligible_uids)
            n_new_treated = len(eligible_uids)
            n_total_treated = n_new_treated  # Assuming no ongoing treatment tracking
        
        # Update results
        self.results['n_started_tr'][sim.t.ti] = n_new_treated
        self.results['n_treated'][sim.t.ti] = n_total_treated
        return


class VaccinationWithWaning(ss.RoutineDelivery):
    """
    Vaccination intervention with waning immunity over time.
    
    This intervention administers vaccines to eligible individuals and manages waning immunity.
    
    Args:
        prob (float or array): Probability of eligible individuals receiving vaccination each timestep.
        booster_prob (float or array): Probability of receiving a booster dose after the initial vaccination.
        dose_interval (float): Time interval in years between initial dose and booster dose.
        age_pars (dict): Parameters to define eligible age groups (min_age, max_age).
        product (ss.Product): The vaccination product to administer.
        **kwargs: Additional keyword arguments passed to ss.RoutineDelivery.
    """
    
    def __init__(self, booster_prob=0.0, dose_interval=None, age_pars=None, product=None, debug=False, **kwargs):
        super().__init__(years=None, prob=None, **kwargs)
        self.booster_prob = booster_prob
        self.dose_interval = dose_interval
        self.age_pars = sc.Pars(age_pars or {})
        self.product = product
        self.debug = debug
        
        # Define states specific to vaccination
        self.define_states(
            ss.State('vaccinated', default=False, label='Vaccinated'),
            ss.FloatArr('t_vaccinated', default=np.nan, label='Time of Vaccination'),
            ss.FloatArr('a_vaccinated', default=np.nan, label='Age at Vaccination'),
            ss.FloatArr('t_to_booster', default=np.nan, label='Time Until Booster'),
            ss.FloatArr('n_doses', default=0, label='Number of Doses')
        )
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Initialize distributions
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.pars.prob)
        self.booster_dist = sim.dists[f'{self.name}_booster_dist'] = ss.bernoulli(p=self.booster_prob)
        
        # Define results if debugging
        if self.debug:
            self.results += ss.Result('immunity', dtype=float, shape=(sim.pars.npts, sim.pars.n_agents), label='Acquired Immunity')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform vaccination and manage waning immunity."""
        sim = self.sim
        
        # Vaccinate eligible individuals
        eligible_uids = self.check_eligibility(sim)
        if len(eligible_uids):
            vaccinated_flags = self.coverage_dist.rvs(n=eligible_uids)
            vaccinated_uids = eligible_uids[vaccinated_flags]
            n_vaccinated = len(vaccinated_uids)
            
            if n_vaccinated:
                self.product.administer(sim.people, vaccinated_uids)
                sim.people.vaccinated[vaccinated_uids] = True
                sim.people.t_vaccinated[vaccinated_uids] = sim.t.ti
                sim.people.a_vaccinated[vaccinated_uids] = sim.people.age[vaccinated_uids]
                sim.people.n_doses[vaccinated_uids] += 1
                sim.people.t_to_booster[vaccinated_uids] = self.dose_interval
    
        # Manage waning immunity
        # Reduce time to booster
        if self.dose_interval:
            eligible_for_booster = sim.people.vaccinated.uids & (sim.people.n_doses == 1) & (sim.people.t_to_booster <= 0.0)
            if len(eligible_for_booster):
                booster_flags = self.booster_dist.rvs(n=eligible_for_booster)
                booster_uids = eligible_for_booster[booster_flags]
                n_boosters = len(booster_uids)
                
                if n_boosters:
                    self.product.administer(sim.people, booster_uids)
                    sim.people.n_doses[booster_uids] += 1
                    sim.people.t_to_booster[booster_uids] = np.inf  # Reset booster timer
        
        # Apply waning logic
        vaccinated_uids = sim.people.vaccinated.uids
        a_vaccinated = sim.people.a_vaccinated[vaccinated_uids]
        t_vaccinated = sim.people.t_vaccinated[vaccinated_uids]
        immunity = tyum.calculate_waning_immunity(sim.year, t_vaccinated, a_vaccinated)
        sim.people.typhoid.immunity_acquired[vaccinated_uids] = immunity
        
        # Update results if debugging
        if self.debug:
            self.results['immunity'][sim.t.ti, vaccinated_uids] = immunity
        
        return


# -- Environmental interventions
class SheddingReduction(ss.Intervention):
    """
    Reduce shedding into the environment.
    
    This intervention uses the "InfectiousnessRedux" product to reduce the shedding rate.
    
    Args:
        prob (float or array): Probability of eligible individuals reducing shedding each timestep.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        product (ss.Product): The shedding reduction product to administer.
        target_attr (str): The attribute path to modify in the simulation (e.g., 'demographics.environmentalpool.cfu_conc').
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, prob=1.0, eligibility=None, product=None, target_attr='demographics.environmentalpool.cfu_conc', **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, name='shedding_reduction', **kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product
        self.target_attr = target_attr
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Register the coverage distribution
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.prob)
        
        # Define results
        self.results += ss.Result('n_reduced', dtype=int, shape=sim.pars.npts, label='Shedding Reduced')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform shedding reduction for this timestep."""
        sim = self.sim
        
        # Determine eligible individuals
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['n_reduced'][sim.t.ti] = 0
            return
        
        # Determine who receives shedding reduction
        reduced_flags = self.coverage_dist.rvs(n=eligible_uids)
        reduced_uids = eligible_uids[reduced_flags]
        n_reduced = len(reduced_uids)
        
        # Apply shedding reduction
        if n_reduced:
            self.product.administer(sim.people.typhoid, reduced_uids)
        
        # Update results
        self.results['n_reduced'][sim.t.ti] = n_reduced
        return
    
    def get_eligibile_uids(self, sim):
        """Determine eligible UIDs based on eligibility criteria."""
        if callable(self.eligibility):
            return self.eligibility(sim)
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            raise ValueError('Eligibility must be a callable or a list of UIDs.')


class EnvironmentalCleanup(ss.Intervention):
    """
    Perform environmental cleanup to reduce environmental contamination.
    
    This intervention directly modifies the environmental contamination levels.
    
    Args:
        prob (float or array): Probability of performing cleanup each timestep.
        cleanup_amount (float): Amount by which to reduce contamination.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        target_attr (str): The attribute path to modify in the simulation (e.g., 'demographics.environmentalpool.cfu_conc').
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, prob=1.0, cleanup_amount=0.5, eligibility=None, target_attr='demographics.environmentalpool.cfu_conc', **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, name='environmental_cleanup', **kwargs)
        self.prob = sc.promotetoarray(prob)
        self.cleanup_amount = cleanup_amount
        self.target_attr = target_attr
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Register the coverage distribution
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.prob)
        
        # Define results
        self.results += ss.Result('n_cleanup', dtype=int, shape=sim.pars.npts, label='Environmental Cleanup Performed')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform environmental cleanup for this timestep."""
        sim = self.sim
        
        # Determine eligible agents (e.g., all since environmental cleanup is global)
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['n_cleanup'][sim.t.ti] = 0
            return
        
        # Determine if cleanup is performed
        cleanup_flags = self.coverage_dist.rvs(n=eligible_uids)
        perform_cleanup = np.any(cleanup_flags)
        n_cleanup = np.sum(cleanup_flags)
        
        # Apply environmental cleanup
        if perform_cleanup:
            # Assuming that the cleanup affects the entire environment
            setattr(sim.demographics.environmentalpool.sv, 'cfu_conc', 
                    getattr(sim.demographics.environmentalpool.sv, 'cfu_conc') * (1 - self.cleanup_amount))
        
        # Update results
        self.results['n_cleanup'][sim.t.ti] = n_cleanup
        return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduce the frequency of environmental exposures.
    
    This intervention modifies the exposure rate parameter, reducing the frequency of exposures.
    
    Args:
        prob (float or array): Probability of eligible individuals reducing exposure each timestep.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        product (ss.Product): The exposure reduction product to administer.
        target_attr (str): The attribute path to modify in the simulation (e.g., 'diseases.typhoid.transmission.lambda').
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, prob=1.0, eligibility=None, product=None, target_attr='diseases.typhoid.transmission.lambda', **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, name='environmental_exposure_reduction', **kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product
        self.target_attr = target_attr
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Register the coverage distribution
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.prob)
        
        # Define results
        self.results += ss.Result('n_reduced', dtype=int, shape=sim.pars.npts, label='Exposure Frequency Reduced')
        
        self.initialized = True
        return
    
    def step(self):
        """Perform environmental exposure reduction for this timestep."""
        sim = self.sim
        
        # Determine eligible individuals
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['n_reduced'][sim.t.ti] = 0
            return
        
        # Determine who receives exposure reduction
        reduced_flags = self.coverage_dist.rvs(n=eligible_uids)
        reduced_uids = eligible_uids[reduced_flags]
        n_reduced = len(reduced_uids)
        
        # Apply exposure reduction
        if n_reduced:
            self.product.administer(sim, reduced_uids)
            # The product should handle modifying the exposure rate
        
        # Update results
        self.results['n_reduced'][sim.t.ti] = n_reduced
        return
    
    def get_eligibile_uids(self, sim):
        """Determine eligible UIDs based on eligibility criteria."""
        if callable(self.eligibility):
            return self.eligibility(sim)
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            raise ValueError('Eligibility must be a callable or a list of UIDs.')


class EnvironmentalSeasonality(ss.Intervention):
    """
    Introduce seasonal variations in environmental factors.
    
    This intervention modifies environmental contamination based on a seasonal pattern.
    
    Args:
        pattern (Pattern): Seasonal pattern to apply to environmental contamination.
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, pattern=None, **kwargs):
        super().__init__(name='environmental_seasonality', **kwargs)
        self.pattern = pattern or Pattern(name='seasonality', pars={'amplitude': 0.5, 'frequency': 1.0})
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Define results
        self.results += ss.Result('seasonal_cfu', dtype=float, shape=sim.pars.npts, label='Seasonal CFUs Added')
        
        self.initialized = True
        return
    
    def step(self):
        """Apply seasonal modulation to environmental contamination."""
        sim = self.sim
        
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(sim.year)
            self.time = self.time[1:]
            # Apply seasonal CFUs to the environment
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc
            sim.demographics.environmentalpool.sv.cfu_conc += seasonal_cfu
            self.results['seasonal_cfu'][sim.t.ti] = seasonal_cfu
        else:
            self.results['seasonal_cfu'][sim.t.ti] = 0.0
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Apply a trapezoidal modulation to environmental factors.
    
    This intervention increases environmental contamination following a trapezoidal pattern.
    
    Args:
        pattern (Pattern): Trapezoidal pattern to apply to environmental contamination.
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, pattern=None, **kwargs):
        super().__init__(name='environmental_trapezoidal_modulation', **kwargs)
        self.pattern = pattern or Pattern(name='trapezoidal', pars={'rise': 0.3, 'plateau': 0.4, 'fall': 0.3})
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Define results
        self.results += ss.Result('trapezoidal_cfu', dtype=float, shape=sim.pars.npts, label='Trapezoidal CFUs Added')
        
        self.initialized = True
        return
    
    def step(self):
        """Apply trapezoidal modulation to environmental contamination."""
        sim = self.sim
        
        if sim.year >= self.start and len(self.time):
            trapezoidal_cfu = self.pattern(sim.year)
            self.time = self.time[1:]
            # Apply trapezoidal CFUs to the environment
            sim.demographics.environmentalpool.sv.cfu_conc += trapezoidal_cfu
            self.results['trapezoidal_cfu'][sim.t.ti] = trapezoidal_cfu
        else:
            self.results['trapezoidal_cfu'][sim.t.ti] = 0.0
        return


class BehavioralChange(ss.Intervention):
    """
    Implement behavioral changes that affect susceptibility and transmissibility.
    
    This intervention modifies individuals' susceptibility and transmissibility based on behavioral patterns.
    
    Args:
        prob (float or array): Probability of eligible individuals changing behavior each timestep.
        eligibility (callable or ss.uids): Function to determine eligibility or a list of eligible UIDs.
        product (ss.Product): The behavioral change product to administer.
        target_attrs (dict): Dictionary specifying which attributes to modify (e.g., {'susceptible': 0.8, 'transmissible': 0.9}).
        **kwargs: Additional keyword arguments passed to ss.Intervention.
    """
    
    def __init__(self, prob=1.0, eligibility=None, product=None, target_attrs=None, **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, name='behavioral_change', **kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product
        self.target_attrs = target_attrs or {}
        return
    
    def init_pre(self, sim):
        super().init_pre(sim)
        
        # Register the coverage distribution
        self.coverage_dist = sim.dists[f'{self.name}_coverage_dist'] = ss.bernoulli(p=self.prob)
        
        # Define results
        self.results += ss.Result('n_changed', dtype=int, shape=sim.pars.npts, label='Behavioral Changes Applied')
        
        self.initialized = True
        return
    
    def step(self):
        """Apply behavioral changes for this timestep."""
        sim = self.sim
        
        # Determine eligible individuals
        eligible_uids = self.get_eligibile_uids(sim)
        
        if not len(eligible_uids):
            self.results['n_changed'][sim.t.ti] = 0
            return
        
        # Determine who changes behavior
        changed_flags = self.coverage_dist.rvs(n=eligible_uids)
        changed_uids = eligible_uids[changed_flags]
        n_changed = len(changed_uids)
        
        # Apply behavioral changes
        if n_changed:
            for attr, factor in self.target_attrs.items():
                setattr(sim.people.typhoid, attr, getattr(sim.people.typhoid, attr) * factor)
        
        # Update results
        self.results['n_changed'][sim.t.ti] = n_changed
        return


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduce infectiousness based on treatment or intervention.
    
    This product modifies individuals' infectiousness levels.
    
    Args:
        multiplier (float): Factor by which to reduce infectiousness (0 < multiplier <= 1).
    """
    
    def __init__(self, multiplier=0.5, **kwargs):
        super().__init__(**kwargs)
        self.multiplier = multiplier
        return
    
    def administer(self, people, uids):
        """
        Apply the infectiousness reduction to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        people.typhoid.infectiousness[uids] *= self.multiplier
        return


class InfectiousnessClearence(ss.Product):
    """
    Clear infectiousness by removing a portion of CFUs each timestep.
    
    This product reduces the infectiousness level based on a clearence rate.
    
    Args:
        clearence_rate (float): Fraction of infectiousness to clear each day.
    """
    
    def __init__(self, clearence_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.clearence_rate = clearence_rate
        return
    
    def administer(self, people, uids):
        """
        Apply infectiousness clearance to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        # Calculate clearence per timestep
        clearence = people.typhoid.infectiousness[uids] * (self.clearence_rate / day2year) * people.sim.pars.dt
        people.typhoid.infectiousness[uids] -= clearence
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the probability of infection after exposure,
    by modifying the 'susceptibility' state.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
    """
    
    def __init__(self, efficacy=1.0, **kwargs):
        super().__init__(**kwargs)
        self.efficacy = efficacy
        return
    
    def administer(self, people, uids):
        """
        Apply the blocking vaccine to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to vaccinate.
        """
        people.typhoid.rel_sus[uids] -= self.efficacy * people.typhoid.immunity[uids]
        people.typhoid.rel_sus = np.clip(people.typhoid.rel_sus, a_min=0.0, a_max=1.0)
        return


class TyphoidVaccine(ss.Vx):
    """
    Create a vaccine intervention that affects the probability of Typhoid infection.
    
    The vaccine can be either "leaky" or "all-or-nothing":
        - Leaky: All vaccinated individuals have reduced susceptibility/transmissibility.
        - All-or-Nothing: Vaccinated individuals are either fully protected or not at all.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): Whether the vaccine is leaky (True) or all-or-nothing (False).
        **kwargs: Additional keyword arguments passed to ss.Vx.
    """
    
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        super().__init__(name='typhoid_vaccine', **kwargs)
        self.efficacy = efficacy
        self.leaky = leaky
        return
    
    def administer(self, people, uids):
        """
        Apply the vaccine to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to vaccinate.
        """
        if self.leaky:
            # Reduce susceptibility and transmissibility proportionally
            people.typhoid.rel_sus[uids] *= (1 - self.efficacy)
            people.typhoid.rel_trans[uids] *= (1 - self.efficacy)
        else:
            # All-or-Nothing: Fully protect or not
            protection_flags = ss.bernoulli(p=self.efficacy).filter(uids)
            protected_uids = uids[protection_flags]
            people.typhoid.rel_sus[protected_uids] = 0.0
            people.typhoid.rel_trans[protected_uids] = 0.0
        return
    '''
FILENAME: typhoidsim/products.py
'''python
"""
Define Typhoid-specific products used in interventions.
"""
import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# Products
__all__ = [
    'InfectiousnessRedux',
    'InfectiousnessClearence',
    'BlockingVaccine',
    'TyphoidVaccine'
]


class InfectiousnessRedux(ss.Product):
    """
    Reduce infectiousness based on treatment or intervention.
    
    This product modifies individuals' infectiousness levels.
    
    Args:
        multiplier (float): Factor by which to reduce infectiousness (0 < multiplier <= 1).
    """
    
    def __init__(self, multiplier=0.5, **kwargs):
        super().__init__(name='infectiousness_redux', **kwargs)
        self.multiplier = multiplier
        return
    
    def administer(self, people, uids):
        """
        Apply the infectiousness reduction to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        people.typhoid.infectiousness[uids] *= self.multiplier
        people.typhoid.infectiousness = np.clip(people.typhoid.infectiousness, a_min=0.0, a_max=None)
        return


class InfectiousnessClearence(ss.Product):
    """
    Clear infectiousness by removing a portion of CFUs each timestep.
    
    This product reduces the infectiousness level based on a clearence rate.
    
    Args:
        clearence_rate (float): Fraction of infectiousness to clear each day.
    """
    
    def __init__(self, clearence_rate=0.2, **kwargs):
        super().__init__(name='infectiousness_clearence', **kwargs)
        self.clearence_rate = clearence_rate
        return
    
    def administer(self, people, uids):
        """
        Apply infectiousness clearance to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        # Calculate clearence per timestep
        clearence = people.typhoid.infectiousness[uids] * (self.clearence_rate / day2year) * people.sim.pars.dt
        people.typhoid.infectiousness[uids] -= clearence
        people.typhoid.infectiousness = np.clip(people.typhoid.infectiousness, a_min=0.0, a_max=None)
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the probability of infection after exposure,
    by modifying the 'susceptibility' state.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
    """
    
    def __init__(self, efficacy=1.0, **kwargs):
        super().__init__(name='blocking_vaccine', **kwargs)
        self.efficacy = efficacy
        return
    
    def administer(self, people, uids):
        """
        Apply the blocking vaccine to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to vaccinate.
        """
        people.typhoid.rel_sus[uids] -= self.efficacy * people.typhoid.immunity[uids]
        people.typhoid.rel_sus = np.clip(people.typhoid.rel_sus, a_min=0.0, a_max=1.0)
        return


class TyphoidVaccine(ss.Product):
    """
    Create a vaccine intervention that affects the probability of Typhoid infection.
    
    The vaccine can be either "leaky" or "all-or-nothing":
        - Leaky: All vaccinated individuals have reduced susceptibility/transmissibility.
        - All-or-Nothing: Vaccinated individuals are either fully protected or not at all.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): Whether the vaccine is leaky (True) or all-or-nothing (False).
        **kwargs: Additional keyword arguments passed to ss.Product.
    """
    
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        super().__init__(name='typhoid_vaccine', **kwargs)
        self.efficacy = efficacy
        self.leaky = leaky
        return
    
    def administer(self, people, uids):
        """
        Apply the vaccine to specified individuals.
        
        Args:
            people (ss.People): The simulation's People object.
            uids (ss.uids): UIDs of individuals to vaccinate.
        """
        if self.leaky:
            # Reduce susceptibility and transmissibility proportionally
            people.typhoid.rel_sus[uids] *= (1 - self.efficacy)
            people.typhoid.rel_trans[uids] *= (1 - self.efficacy)
            people.typhoid.rel_sus = np.clip(people.typhoid.rel_sus, a_min=0.0, a_max=1.0)
            people.typhoid.rel_trans = np.clip(people.typhoid.rel_trans, a_min=0.0, a_max=1.0)
        else:
            # All-or-Nothing: Fully protect or not
            protection_flags = ss.bernoulli(p=self.efficacy).filter(uids)
            protected_uids = uids[protection_flags]
            people.typhoid.rel_sus[protected_uids] = 0.0
            people.typhoid.rel_trans[protected_uids] = 0.0
        return
