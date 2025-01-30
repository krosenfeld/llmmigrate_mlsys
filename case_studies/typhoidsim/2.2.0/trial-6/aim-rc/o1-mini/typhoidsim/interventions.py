
"""
Define Typhoid-specific treatments and diagnostics (interventions).
Includes interventions (e.g., campaigns that find eligible people) and products.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim  # Assuming this is a local module with specific definitions

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# -- Treatments

class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) Typhoid subjects.

    Expected to use the "InfectiousnessRedux" product, which results in a reduction
    or blocking in shedding by modifying the agent's infectiousness level.

    Mechanics:
    - Find eligible acute agents who seek treatment today
    - Decide who receives treatment based on probability
    - Apply the "InfectiousnessRedux" product to reduce shedding
    - Update results on how many were treated
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        """
        Initialize the AcuteTreatment intervention.

        Args:
            product (Product): The product to apply (e.g., InfectiousnessRedux).
            prob (float or array): Probability of eligible individuals receiving treatment.
            eligibility (array or callable): Criteria to determine eligible individuals.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        return

    def init_pre(self, sim):
        """Initialize the treatment with simulation-specific data."""
        super().init_pre(sim)
        self.results += ss.Result('n_treated', dtype=int, label='Number Treated')
        return

    def apply(self, sim):
        """Apply the acute treatment to eligible agents."""
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.ti] = newly_treated
        return receive_uids

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep.
        Eligible agents are those in the acute stage who seek treatment today.

        Args:
            sim (Sim): The simulation object.

        Returns:
            ss.uids: UIDs of eligible agents.
        """
        acute_uids = sim.people.states['typhoid']['acute'].uids
        seeks_treatment = sim.people.states['typhoid']['ti_seek_trtmnt'] == sim.ti
        seeks_treatment = sim.people.states['typhoid']['ti_seek_trtmnt'][seeks_treatment].uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection.
    It clears all types of Typhoid infections: prepatent, acute, subclinical, chronic.

    Expected to use the "InfectiousnessClearance" product,
    which reduces shedding by modifying the infectiousness level.

    Mechanics:
    - Find eligible infected agents
    - Apply clearance product to reduce infectiousness
    - Update results on how many were treated and started treatment
    - Reset states for cleared infections
    """
    
    def __init__(self, product=None, eligibility=None, **kwargs):
        """
        Initialize the InfectionClearance intervention.

        Args:
            product (Product): The product to apply (e.g., InfectiousnessClearance).
            eligibility (array or callable): Criteria to determine eligible individuals.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(product=product, eligibility=eligibility, **kwargs)
        self.treated = ss.BoolArr('treated')
        return
    
    def init_pre(self, sim):
        """Initialize the clearance intervention with simulation-specific data."""
        super().init_pre(sim)
        self.results += ss.Result('n_treated', dtype=int, label='Number Treated')
        self.results += ss.Result('n_started_tr', dtype=int, label='Number Started Treatment')
        return
    
    def apply(self, sim):
        """Apply the infection clearance to eligible agents."""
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
    
        # Reset states for cleared infections
        cleared_uids = sim.people.typhoid.infectiousness < 0.0
        cleared_uids = sim.people.uid[cleared_uids]
        if len(cleared_uids):
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.t.now('year')
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.t.now('year') + 1.0
            # Reset additional states if necessary
            sim.people.typhoid.states.reset_cleared(cleared_uids)
            sim.people.typhoid.update_results()
    
        return new_patients, under_treatment

    def get_eligible(self, sim):
        """
        Get candidates for infection clearance on this timestep.
        Eligible agents are those currently infected.

        Args:
            sim (Sim): The simulation object.

        Returns:
            tuple of ss.uids: (new_patients, under_treatment)
        """
        infected_uids = sim.people.states['typhoid']['infected'].uids
        under_treatment = self.treated.uids.intersect(infected_uids)
        new_patients = infected_uids.intersect(~under_treatment)
        return new_patients, under_treatment


# -- Environmental Interventions

class SheddingReduction(ss.Intervention):
    """
    Reduces shedding into the environment, simulating sanitation interventions.
    Expected to use the "InfectiousnessRedux" product to lower the shedding level.
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        """
        Initialize the SheddingReduction intervention.

        Args:
            product (Product): The product to apply (e.g., InfectiousnessRedux).
            prob (float or array): Probability of eligible individuals receiving the intervention.
            eligibility (array or callable): Criteria to determine eligible individuals.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        return
    
    def init_pre(self, sim):
        """Initialize shedding reduction with simulation-specific data."""
        super().init_pre(sim)
        self.results += ss.Result('efficacy', dtype=float, label='Efficacy of Shedding Reduction')
        self.results += ss.Result('effective_shedding', dtype=float, label='Effective Shedding After Reduction')
        return
    
    def apply(self, sim):
        """Apply shedding reduction to eligible agents."""
        eligible_uids = self.check_eligibility()
        self.coverage_dist.set(p=self.prob)
        treated_uids = self.coverage_dist.filter(eligible_uids)
        if len(treated_uids):
            self.product.administer(sim.people, treated_uids)
        self.results['efficacy'][sim.ti] = self.product.efficacy  # Assuming the product has an 'efficacy' attribute
        self.results['effective_shedding'][sim.ti] = sim.demographics.environmentalpool.shedding_rate[treated_uids].mean()
        return treated_uids


class EnvironmentalCleanup(ss.Intervention):
    """
    Cleans up the environment to reduce the concentration of pathogens.
    Expected to use a product that directly modifies environmental concentrations.
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        """
        Initialize the EnvironmentalCleanup intervention.

        Args:
            product (Product): The product to apply (e.g., EnvironmentalCleanupProduct).
            prob (float or array): Probability of eligible areas receiving cleanup.
            eligibility (array or callable): Criteria to determine eligible areas.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        return
    
    def init_pre(self, sim):
        """Initialize environmental cleanup with simulation-specific data."""
        super().init_pre(sim)
        self.results += ss.Result('efficacy', dtype=float, label='Efficacy of Cleanup')
        self.results += ss.Result('effective_cfu_conc', dtype=float, label='Effective CFU Concentration After Cleanup')
        return
    
    def apply(self, sim):
        """Apply environmental cleanup to eligible areas."""
        eligible_uids = self.check_eligibility()
        self.coverage_dist.set(p=self.prob)
        treated_uids = self.coverage_dist.filter(eligible_uids)
        if len(treated_uids):
            self.product.administer(sim.demographics.environmentalpool, treated_uids)
        self.results['efficacy'][sim.ti] = self.product.efficacy  # Assuming the product has an 'efficacy' attribute
        self.results['effective_cfu_conc'][sim.ti] = sim.demographics.environmentalpool.cfu_conc.mean()
        return treated_uids


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduces the frequency of exposures to the environment, simulating behavioral changes.
    Efficacy is a multiplier on the exposure rate.
    """
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        """
        Initialize the EnvironmentalExposureReduction intervention.

        Args:
            product (Product): The product to apply (e.g., ExposureReductionProduct).
            prob (float or array): Probability of eligible individuals reducing exposure.
            eligibility (array or callable): Criteria to determine eligible individuals.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(product=product, prob=prob, eligibility=eligibility, **kwargs)
        return
    
    def init_pre(self, sim):
        """Initialize environmental exposure reduction."""
        super().init_pre(sim)
        self.results += ss.Result('efficacy', dtype=float, label='Efficacy of Exposure Reduction')
        self.results += ss.Result('effective_exposure_rate', dtype=float, label='Effective Exposure Rate After Reduction')
        return
    
    def apply(self, sim):
        """Apply environmental exposure reduction to eligible agents."""
        eligible_uids = self.check_eligibility()
        self.coverage_dist.set(p=self.prob)
        treated_uids = self.coverage_dist.filter(eligible_uids)
        if len(treated_uids):
            self.product.administer(sim.diseases.typhoid, treated_uids)
        self.results['efficacy'][sim.ti] = self.product.efficacy  # Assuming the product has an 'efficacy' attribute
        self.results['effective_exposure_rate'][sim.ti] = sim.diseases.typhoid.transmission.exposure_rate.mean()
        return treated_uids


class EnvironmentalSeasonality(ss.Intervention):
    """
    Modulates environmental concentrations based on seasonal patterns.
    """
    
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, **kwargs):
        """
        Initialize the EnvironmentalSeasonality intervention.

        Args:
            start_year (float): The year to start applying seasonality.
            dur (float): Duration in years for applying seasonality.
            seasonal_pattern (callable): Function defining seasonal CFU variations.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.seasonal_pattern = seasonal_pattern  # Pattern determining seasonal fluctuations
        self.time = None
        self.ti = 0  # Time index relative to the start of the simulation
        self.results += ss.Result('seasonal_cfu', dtype=float, label='Seasonal CFUs')
        return
    
    def init_pre(self, sim):
        """Initialize environmental seasonality."""
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.end - sim.pars.start
        self.time = np.arange(0, self.dur, sim.pars.dt)
        return
    
    def apply(self, sim):
        """Apply seasonal modulation to environmental CFU concentrations."""
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.seasonal_pattern(sim.year)
            sim.demographics.environmentalpool.cfu_conc += seasonal_cfu
            self.results['seasonal_cfu'][sim.ti] = seasonal_cfu
            self.time = self.time[1:]
            self.ti += 1
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Applies a trapezoidal modulation to environmental transmission factors.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the EnvironmentalTrapezoidalModulation intervention.

        Args:
            target_attr_path (list): Path to the attribute to modulate.
            target_baseline (float): Baseline value of the target attribute before modulation.
            **kwargs: Additional arguments passed to ss.Intervention.
        """
        super().__init__(**kwargs)
        self.target_attr_path = kwargs.get('target_attr_path', ['diseases', 'typhoid', 'transmission', 'rel_trans'])
        self.target_baseline = kwargs.get('target_baseline', None)
        return
    
    def init_pre(self, sim):
        """Initialize the trapezoidal modulation."""
        super().init_pre(sim)
        if self.target_baseline is None:
            self.target_baseline = self._get_target_baseline(sim)
        self.results += ss.Result('efficacy', dtype=float, label='Efficacy of Trapezoidal Modulation')
        self.results += ss.Result('effective_rel_trans', dtype=float, label='Effective Relative Transmission')
        return
    
    def apply(self, sim):
        """Apply trapezoidal modulation to relative transmission."""
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(sim.year)
            rel_trans = self.target_baseline * (1.0 - efficacy)
            self._set_target_val(sim, rel_trans)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_rel_trans'][sim.ti] = rel_trans
            self.time = self.time[1:]
            self.ti += 1
        return
    
    def _get_target_baseline(self, sim):
        """Retrieve the baseline value for the target attribute."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_val(self, sim, value):
        """Set the value for the target attribute."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, value)
        return


# -- Products

class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. Applied to agents undergoing acute treatment
    to reduce their shedding level by a specified multiplier.
    
    Args:
        efficacy (float): Efficacy multiplier to apply (0 < efficacy <= 1).
    """
    
    def __init__(self, efficacy=0.5, **kwargs):
        """
        Initialize the InfectiousnessRedux product.

        Args:
            efficacy (float): Efficacy multiplier (0 < efficacy <= 1).
            **kwargs: Additional arguments passed to ss.Product.
        """
        super().__init__(**kwargs)
        self.efficacy = efficacy
        return
    
    def administer(self, people, uids):
        """Apply the infectiousness reduction to the specified agents."""
        people.typhoid.infectiousness[uids] *= self.efficacy
        return


class InfectiousnessClearance(ss.Product):
    """
    Clears or reduces infectiousness by a specified rate.
    Applied to agents undergoing infection clearance treatment.
    
    Args:
        clearance_rate (float): Fraction of infectiousness to clear per year (0 < clearance_rate <= 1).
    """
    
    def __init__(self, clearance_rate=0.2, **kwargs):
        """
        Initialize the InfectiousnessClearance product.

        Args:
            clearance_rate (float): Fraction of infectiousness to clear per year.
            **kwargs: Additional arguments passed to ss.Product.
        """
        super().__init__(**kwargs)
        self.clearance_rate = clearance_rate
        return
    
    def administer(self, people, uids):
        """Apply the infectiousness clearance to the specified agents."""
        # Calculate how much infectiousness is cleared this timestep
        factor = self.sim.t.dt / day2year  # Convert to per timestep
        clearance_amount = people.typhoid.infectiousness[uids] * (self.clearance_rate * factor)
        people.typhoid.infectiousness[uids] -= clearance_amount
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that affects the probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity).
    If the immunity level is 0, the agent can't acquire an infection.
    If the level is 1.0, the agent can fully acquire the infection.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): Whether the vaccine is leaky (default True).
    """
    
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        """
        Initialize the BlockingVaccine product.

        Args:
            efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
            leaky (bool): Whether the vaccine is leaky (default True).
            **kwargs: Additional arguments passed to ss.Product.
        """
        super().__init__(**kwargs)
        self.efficacy = efficacy
        self.leaky = leaky
        return
    
    def administer(self, people, uids):
        """Apply the blocking vaccine to the specified agents."""
        if self.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.efficacy)
        else:
            survive = ss.Dist(distname='bernoulli', p=1.0 - self.efficacy).rvs(n=len(uids))
            people.typhoid.rel_sus[uids[~survive]] *= 0.0
        return


class TyphoidVaccine(ss.Vaccination):
    """
    Create a Typhoid vaccine that affects the probability of infection.
    
    The vaccine can be either "leaky", reducing susceptibility by a factor,
    or "all-or-none", where it fully protects some fraction of vaccinated individuals.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): Whether the vaccine is leaky (default True).
    """
    
    def __init__(self, efficacy=0.9, leaky=True, **kwargs):
        """
        Initialize the TyphoidVaccine intervention.

        Args:
            efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
            leaky (bool): Whether the vaccine is leaky (default True).
            **kwargs: Additional arguments passed to ss.Vaccination.
        """
        super().__init__(**kwargs)
        self.product = BlockingVaccine(efficacy=efficacy, leaky=leaky)
        return
