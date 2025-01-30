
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
__all__ += [
    'SheddingReduction', 
    'EnvironmentalCleanup', 
    'EnvironmentalExposureReduction',
    'EnvironmentalSeasonality', 
    'EnvironmentalTrapezoidalModulation'
]
# Interventions that are not treatments but change some of the agents properties
__all__ += ['BehavioralChange']
# Products
__all__ += [
    'InfectiousnessRedux', 
    'InfectiousnessClearance', 
    'BlockingVaccine',
    'TyphoidVaccine'
]


# -- Treatments
class BaseTest(ss.Intervention):
    """
    Base class for diagnostic testing interventions.
    
    Handles eligibility, testing coverage, and result logging.
    
    Args:
        prob_t (float or array): Probability of eligible population receiving the test per timestep.
        prob_tp (float or array): Probability of a positive test result given the individual is infected.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
    """
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            prob_t=prob_t, 
            prob_tp=prob_tp, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        # Define states
        self.define_states(
            tested=ss.BoolArr('tested', default=False),
            positive=ss.BoolArr('positive', default=False),
            ti_tested=ss.FloatArr('ti_tested'),
            ti_positive=ss.FloatArr('ti_positive')
        )
        # Define distributions using the Dists container
        self.dists.coverage = ss.bernoulli(p=self.pars.prob_t, name='coverage_dist').init()
        self.dists.test = ss.bernoulli(p=self.pars.prob_tp, name='test_dist').init()
        return

    def init_post(self):
        """ Initialize results after all modules have been linked."""
        super().init_post()
        # Initialize results for diagnostics
        self.results += ss.Result(
            name='new_positive', 
            dtype=int, 
            scale=True, 
            label="New Positive Cases"
        )
        self.results += ss.Result(
            name='new_tested', 
            dtype=int, 
            scale=True, 
            label="New Tested Individuals"
        )
        self.results += ss.Result(
            name='positivity', 
            dtype=float, 
            scale=False, 
            label="Positivity Rate"
        )
        # Set default eligibility if not provided
        if self.pars.eligibility is None:
            self.pars.eligibility = self.check_eligibility
        return

    def step(self):
        """
        Perform the testing intervention:
        1. Identify eligible individuals.
        2. Determine who gets tested based on coverage probability.
        3. Determine positive test results based on true positive probability.
        4. Update states and results accordingly.
        """
        sim = self.sim

        # Reset positivity for individuals no longer infected
        self.check_still_positive(sim)

        # Determine eligible individuals
        eligible_uids = self._eligibility(sim)

        # Determine who gets tested
        tested_bools = self.dists.coverage.rvs(n=len(eligible_uids))
        tested_uids = eligible_uids[tested_bools]

        # Determine who tests positive among the tested and infected
        infected_uids = sim.people.typhoid.infected.uids
        tested_infected_uids = tested_uids.intersect(infected_uids)
        positive_bools = self.dists.test.rvs(n=len(tested_infected_uids))
        tested_positive_uids = tested_infected_uids[positive_bools]

        # Update state arrays
        self.tested[tested_uids] = True
        self.positive[tested_positive_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_positive_uids] = sim.ti

        # Update results
        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_positive_uids)
        if len(tested_uids) > 0:
            self.results['positivity'][sim.ti] = len(tested_positive_uids) / len(tested_uids)
        else:
            self.results['positivity'][sim.ti] = 0.0

        return tested_uids

    def check_still_positive(self, sim):
        """
        Reset the positive state for individuals who are no longer infected.
        """
        no_longer_infected = (~sim.people.typhoid.infected).uids
        self.positive[no_longer_infected] = False
        return

    def check_eligibility(self, sim):
        """
        Default eligibility: Chronic carriers who haven't been tested yet.
        """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        """
        Internal method to handle eligibility determination.
        """
        if callable(self.pars.eligibility):
            if self.pars.eligibility_kwargs:
                return self.pars.eligibility(sim, **self.pars.eligibility_kwargs)
            else:
                return self.pars.eligibility(sim)
        elif isinstance(self.pars.eligibility, ss.uids):
            return self.pars.eligibility
        else:
            raise TypeError('Eligibility must be a callable or an ss.uids object.')
    

class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.
    
    Expected to use the "InfectiousnessRedux" product, reducing infectiousness during the acute phase.
    
    Args:
        prob (float or array): Probability of eligible acute individuals receiving treatment per timestep.
        efficacy (float): Multiplier applied to infectiousness upon treatment.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
    """
    def __init__(self, prob=1.0, efficacy=0.5, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            prob=prob, 
            efficacy=efficacy, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        # Define states
        self.define_states(
            treated=ss.BoolArr('treated', default=False)
        )
        # Define distributions
        self.dists.coverage = ss.bernoulli(p=self.pars.prob, name='coverage_dist').init()
        return

    def init_post(self):
        """ Initialize results after all modules have been linked."""
        super().init_post()
        # Initialize results for acute treatment
        self.results += ss.Result(
            name='n_treated', 
            dtype=int, 
            scale=True, 
            label="Number Treated Acute"
        )
        return

    def step(self):
        """
        Perform the acute treatment:
        1. Identify untreated acute individuals.
        2. Determine who receives treatment based on coverage probability.
        3. Apply the infectiousness reduction.
        4. Update states and results accordingly.
        """
        sim = self.sim

        # Identify eligible acute individuals
        eligible_uids = sim.people.typhoid.acute.uids & ~self.treated.uids

        # Determine who receives treatment
        treatment_bools = self.dists.coverage.rvs(n=len(eligible_uids))
        treated_uids = eligible_uids[treatment_bools]

        # Apply infectiousness reduction using the product
        if hasattr(self, 'product') and isinstance(self.product, ss.Product):
            self.product.administer(sim.people, treated_uids)
            self.treated[treated_uids] = True

        # Update results
        self.results['n_treated'][sim.ti] = len(treated_uids)

        return treated_uids


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection.
    
    Expected to use the "InfectiousnessClearance" product, effectively reducing infectiousness over time.
    
    Args:
        prob (float or array): Probability of eligible individuals receiving clearance per timestep.
        clearance_rate (float): Rate at which infectiousness is cleared per timestep.
        eligibility (callable or ss.uids): Function or array determining eligible individuals for clearance.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
    """
    def __init__(self, prob=1.0, clearance_rate=0.2, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            prob=prob, 
            clearance_rate=clearance_rate, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        # Define states
        self.define_states(
            treated=ss.BoolArr('treated', default=False)
        )
        # Define distributions
        self.dists.coverage = ss.bernoulli(p=self.pars.prob, name='coverage_dist').init()
        return

    def init_post(self):
        """ Initialize results after all modules have been linked."""
        super().init_post()
        # Initialize results for infection clearance
        self.results += ss.Result(
            name='n_treated', 
            dtype=int, 
            scale=True, 
            label="Number Treated for Clearance"
        )
        self.results += ss.Result(
            name='n_started_tr', 
            dtype=int, 
            scale=True, 
            label="Number Started Treatment Today"
        )
        return

    def step(self):
        """
        Perform infection clearance:
        1. Identify infected individuals eligible for clearance.
        2. Determine who receives clearance based on coverage probability.
        3. Apply the infectiousness clearance.
        4. Update states and results accordingly.
        """
        sim = self.sim

        # Identify eligible infected individuals
        eligible_uids = sim.people.typhoid.infected.uids & ~self.treated.uids

        # Determine who receives clearance
        clearance_bools = self.dists.coverage.rvs(n=len(eligible_uids))
        cleared_uids = eligible_uids[clearance_bools]

        # Apply infectiousness clearance using the product
        if hasattr(self, 'product') and isinstance(self.product, ss.Product):
            self.product.administer(sim, cleared_uids)
            self.treated[cleared_uids] = True

        # Update results
        self.results['n_treated'][sim.ti] = len(cleared_uids)
        self.results['n_started_tr'][sim.ti] = len(cleared_uids)

        return cleared_uids


class VaccinationWithWaning(ss.Intervention):
    """
    Vaccination intervention with waning immunity.
    
    Applies a vaccination product that provides temporary immunity, which wanes over time.
    
    Args:
        prob (float or array): Probability of eligible population receiving the vaccine per timestep.
        booster_prob (float): Probability of receiving a booster dose after the dose interval.
        dose_interval (float): Time in years between the initial dose and booster dose.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
        efficacy (float): Efficacy of the vaccine.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, prob=1.0, booster_prob=0.0, dose_interval=None, eligibility=None, eligibility_kwargs=None, efficacy=0.9, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            prob=prob, 
            booster_prob=booster_prob, 
            dose_interval=dose_interval, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs,
            efficacy=efficacy
        )
        # Define states
        self.define_states(
            vaccinated=ss.BoolArr('vaccinated'),
            t_vaccinated=ss.FloatArr('t_vaccinated', default=np.nan),
            a_vaccinated=ss.FloatArr('a_vaccinated', default=np.nan),
            t_to_booster=ss.FloatArr('t_to_booster', default=np.nan),
            n_doses=ss.FloatArr('n_doses', default=0)
        )
        # Define distributions
        self.dists.coverage = ss.bernoulli(p=self.pars.prob, name='coverage_dist').init()
        self.dists.booster = ss.bernoulli(p=self.pars.booster_prob, name='booster_dist').init()
        return

    def init_post(self):
        """ Initialize results after all modules have been linked."""
        super().init_post()
        # Initialize results for vaccination
        self.results += ss.Result(
            name='n_vaccinated', 
            dtype=int, 
            scale=True, 
            label="Number Vaccinated"
        )
        self.results += ss.Result(
            name='n_boosters', 
            dtype=int, 
            scale=True, 
            label="Number Received Booster"
        )
        self.results += ss.Result(
            name='immunity', 
            dtype=float, 
            scale=False, 
            label="Acquired Immunity Level"
        )
        return

    def step(self):
        """
        Perform the vaccination intervention:
        1. Identify eligible individuals for initial vaccination.
        2. Determine who receives the initial vaccine based on coverage probability.
        3. Update vaccination states and schedule boosters if necessary.
        4. Apply waning immunity.
        5. Update results accordingly.
        """
        sim = self.sim

        # Step 1: Identify eligible individuals for initial vaccination
        eligible_uids = self._eligibility(sim)
        eligible_not_vaccinated = eligible_uids & ~self.vaccinated.uids

        # Step 2: Determine who receives the initial vaccine
        vaccinate_bools = self.dists.coverage.rvs(n=len(eligible_not_vaccinated))
        newly_vaccinated_uids = eligible_not_vaccinated[vaccinate_bools]

        # Step 3: Update vaccination states
        if len(newly_vaccinated_uids):
            self.vaccinated[newly_vaccinated_uids] = True
            self.t_vaccinated[newly_vaccinated_uids] = sim.year
            self.a_vaccinated[newly_vaccinated_uids] = sim.people.age[newly_vaccinated_uids]
            self.n_doses[newly_vaccinated_uids] += 1
            if self.pars.booster_prob > 0.0 and self.pars.dose_interval is not None:
                self.t_to_booster[newly_vaccinated_uids] = self.pars.dose_interval

        # Step 4: Determine who receives booster doses
        if self.pars.booster_prob > 0.0 and self.pars.dose_interval is not None:
            ready_for_booster = (self.vaccinated.uids & (self.t_to_booster <= 0.0))
            booster_bools = self.dists.booster.rvs(n=len(ready_for_booster))
            boosted_uids = ready_for_booster[booster_bools]
            if len(boosted_uids):
                boosted_uids = boosted_uids.intersect(self.vaccinated.uids)  # Ensure still vaccinated
                self.n_doses[boosted_uids] += 1
                self.t_to_booster[boosted_uids] = np.inf  # Reset booster timer

        # Step 5: Apply waning immunity
        vaccinated_uids = self.vaccinated.uids
        if len(vaccinated_uids):
            acquired_immunity = self.pars.efficacy * np.ones(len(vaccinated_uids))
            # Apply waning (simple linear decay; replace with more complex patterns if needed)
            waning_rate = 1.0 / day2year  # Example: immunity decays by 1 per year
            sim.diseases.typhoid.immunity_acquired[vaccinated_uids] = (
                acquired_immunity - waning_rate * sim.dt
            ).clip(min=0.0)

        # Update results
        self.results['n_vaccinated'][sim.ti] = len(newly_vaccinated_uids)
        self.results['n_boosters'][sim.ti] = len(boosted_uids)
        self.results['immunity'][sim.ti] = sim.diseases.typhoid.immunity_acquired[vaccinated_uids].mean()

        return newly_vaccinated_uids


# -- Environmental Interventions
class SheddingReduction(ss.Intervention):
    """
    Reduces the shedding rate of individuals into the environment.
    
    This intervention is expected to use the "InfectiousnessRedux" product.
    
    Args:
        start_year (float): Year to start the intervention.
        dur (float): Duration of the intervention in years.
        efficacy (float or Pattern): Efficacy multiplier to apply to shedding rate.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            efficacy=efficacy, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        return

    def step(self):
        """
        Apply shedding rate reduction during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                efficacy = self.pars.efficacy(sim.ti)
                sim.demographics.environmentalpool.transmission.shedding_rate *= (1 - efficacy)
                self.results['effectiveness'][sim.ti] = efficacy
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.demographics.environmentalpool.transmission.shedding_rate /= (1 - self.pars.efficacy(sim.ti - self.pars.dur))
        return


class EnvironmentalCleanup(ss.Intervention):
    """
    Cleans up the environment to reduce CFU concentrations.
    
    Args:
        start_year (float): Year to start the cleanup.
        dur (float): Duration of cleanup in years.
        efficacy (float or Pattern): Efficacy multiplier to apply to environment CFUs.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            efficacy=efficacy
        )
        return

    def step(self):
        """
        Apply environmental cleanup during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                efficacy = self.pars.efficacy(sim.ti)
                sim.demographics.environmentalpool.sv.cfu_conc *= (1 - efficacy)
                self.results['effectiveness'][sim.ti] = efficacy
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.demographics.environmentalpool.sv.cfu_conc /= (1 - self.pars.efficacy(sim.ti - self.pars.dur))
        return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduces the exposure rate of individuals to the environment.
    
    This intervention is expected to use the "EnvironmentalExposureReduction" product.
    
    Args:
        start_year (float): Year to start the intervention.
        dur (float): Duration of the intervention in years.
        efficacy (float or Pattern): Efficacy multiplier to apply to exposure rate.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            efficacy=efficacy, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        return

    def step(self):
        """
        Apply exposure reduction during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                efficacy = self.pars.efficacy(sim.ti)
                sim.diseases.typhoid.transmission.exposure2env_rate *= (1 - efficacy)
                self.results['effectiveness'][sim.ti] = efficacy
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.diseases.typhoid.transmission.exposure2env_rate /= (1 - self.pars.efficacy(sim.ti - self.pars.dur))
        return


class EnvironmentalSeasonality(ss.Intervention):
    """
    Introduces seasonality to environmental transmission.
    
    Args:
        start_year (float): Year to start seasonality.
        dur (float): Duration of seasonality effect in years.
        seasonal_pattern (Pattern): Temporal pattern for seasonality.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            seasonal_pattern=seasonal_pattern
        )
        self.define_states(
            seasonal_effect=ss.FloatArr('seasonal_effect', default=0.0)
        )
        return

    def init_post(self):
        """ Initialize results after all modules have been linked."""
        super().init_post()
        self.results += ss.Result(
            name='seasonal_factor', 
            dtype=float, 
            scale=False, 
            label="Seasonal Transmission Factor"
        )
        return

    def step(self):
        """
        Apply seasonal modulation during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                seasonal_factor = self.pars.seasonal_pattern(sim.ti)
                sim.diseases.typhoid.transmission.rel_sus *= seasonal_factor
                self.results['seasonal_factor'][sim.ti] = seasonal_factor
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.diseases.typhoid.transmission.rel_sus /= self.pars.seasonal_pattern(sim.ti - self.pars.dur)
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Applies a trapezoidal modulation to environmental factors.
    
    Args:
        start_year (float): Year to start modulation.
        dur (float): Duration of modulation in years.
        modulation_pattern (Pattern): Trapezoidal temporal pattern.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, modulation_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            modulation_pattern=modulation_pattern
        )
        return

    def step(self):
        """
        Apply trapezoidal modulation during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                modulation_factor = self.pars.modulation_pattern(sim.ti)
                sim.diseases.typhoid.transmission.rel_trans *= modulation_factor
                self.results['modulation_factor'][sim.ti] = modulation_factor
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.diseases.typhoid.transmission.rel_trans /= self.pars.modulation_pattern(sim.ti - self.pars.dur)
        return


class BehavioralChange(ss.Intervention):
    """
    Simulates behavioral changes that affect susceptibility and transmissibility.
    
    Args:
        start_year (float): Year to start behavioral change.
        dur (float): Duration of behavioral change in years.
        efficacy (float or Pattern): Efficacy multiplier to apply to susceptibility and transmissibility.
        eligibility (callable or ss.uids): Function or array determining eligible individuals.
        eligibility_kwargs (dict): Additional arguments for the eligibility function if callable.
        **kwargs (dict): Additional keyword arguments passed to ss.Intervention.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Define parameters
        self.define_pars(
            start_year=start_year, 
            dur=dur, 
            efficacy=efficacy, 
            eligibility=eligibility, 
            eligibility_kwargs=eligibility_kwargs
        )
        return

    def step(self):
        """
        Apply behavioral changes during the intervention period.
        """
        sim = self.sim
        current_year = sim.year

        if self.pars.start_year and self.pars.dur:
            if self.pars.start_year <= current_year < self.pars.start_year + self.pars.dur:
                efficacy = self.pars.efficacy(sim.ti)
                sim.diseases.typhoid.rel_sus *= (1.0 - efficacy)
                sim.diseases.typhoid.rel_trans *= (1.0 - efficacy)
                self.results['efficacy'][sim.ti] = efficacy
            elif current_year >= self.pars.start_year + self.pars.dur:
                sim.diseases.typhoid.rel_sus /= (1.0 - self.pars.efficacy(sim.ti - self.pars.dur))
                sim.diseases.typhoid.rel_trans /= (1.0 - self.pars.efficacy(sim.ti - self.pars.dur))
        return


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. Applies a multiplier to an individual's infectiousness.
    
    Args:
        multiplier (float): Multiplier to apply to infectiousness.
    """
    def __init__(self, multiplier=0.5, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(multiplier=multiplier)
        return

    def administer(self, people, uids):
        """
        Apply the infectiousness reduction to specified individuals.
        
        Args:
            people (People): The People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Clearance of infectiousness over time. Applies a gradual reduction to an individual's infectiousness.
    
    Args:
        clearance_rate (float): Fraction of infectiousness cleared per timestep.
    """
    def __init__(self, clearance_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(clearance_rate=clearance_rate)
        return

    def administer(self, sim, uids):
        """
        Apply infectiousness clearance to specified individuals.
        
        Args:
            sim (Sim): The simulation object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        # Calculate clearance based on timestep
        clearance = sim.people.typhoid.infectiousness[uids] * self.pars.clearance_rate * sim.t.dt_year
        sim.people.typhoid.infectiousness[uids] -= clearance
        sim.people.typhoid.infectiousness[uids] = sim.people.typhoid.infectiousness[uids].clip(min=0.0)
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that affects the probability of infection after exposure by modifying susceptibility.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
    """
    def __init__(self, efficacy=0.9, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(efficacy=efficacy)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine effect to specified individuals.
        
        Args:
            people (People): The People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        return


class TyphoidVaccine(ss.Vx):
    """
    Typhoid Vaccine that affects susceptibility and transmissibility.
    
    Args:
        efficacy (float): Efficacy of the vaccine.
        leaky (bool): If True, vaccine reduces susceptibility by a constant factor. If False, vaccine provides full protection with probability equal to efficacy.
        **kwargs (dict): Additional keyword arguments passed to ss.Vx.
    """
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            efficacy=efficacy, 
            leaky=leaky
        )
        return

    def administer(self, people, uids):
        """
        Apply vaccine effect to specified individuals.
        
        Args:
            people (People): The People object.
            uids (ss.uids): UIDs of individuals to modify.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
            people.typhoid.rel_trans[uids] *= (1.0 - self.pars.efficacy)
        else:
            protection = ss.bernoulli(p=self.pars.efficacy).rvs(n=len(uids))
            protected_uids = uids[protection]
            people.typhoid.rel_sus[protected_uids] = 0.0
            people.typhoid.rel_trans[protected_uids] = 0.0
        return

