
# FILENAME: typhoidsim/interventions.py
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
# Environmental interventions
__all__ += ['SheddingReduction', 'EnvironmentalExposureReduction', 'EnvironmentalCleanup',
           'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation']
# Behavioral interventions
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
           'TyphoidVaccine']


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.define_pars(multiplier=0.5)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Complete clearance of infectiousness. This product is applied to infected individuals
    and results in the immediate removal of infectiousness and resetting of infection states.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.define_pars(clearance_rate=1.0)  # 100% clearance
        return

    def administer(self, sim, uids):
        # Clear infectiousness
        sim.people.typhoid.infectiousness[uids] = 0.0

        # Reset infection states
        for state in ["prepatent", "acute", "subclinical", "chronic"]:
            sim.people.typhoid.statesdict[state][uids] = False

        # Reset time-related states
        for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                      "ti_subclinical", "ti_chronic", "ti_dead"]:
            sim.people.typhoid.statesdict[state][uids] = np.nan

        # Set recovered state and time
        sim.people.typhoid.statesdict["recovered"][uids] = True
        sim.people.typhoid.statesdict["ti_recovered"][uids] = sim.t.now('year')
        sim.people.typhoid.statesdict["ti_susceptible"][uids] = sim.t.now('year') + 1

        # Update prevalence
        sim.people.typhoid.update_results()

        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection; if the level is 1.0, it can acquire the infection.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__(pars=pars, **kwargs)
        self.define_pars(efficacy=0.9, leaky=True)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            # Leaky vaccine: Reduce susceptibility proportionally
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # All-or-nothing vaccine: Randomly grant full protection
            protection = ss.randint(low=0, high=100, dtype=np.int64).rvs(uids)
            protected = protection < (self.pars.efficacy * 100)
            people.typhoid.rel_sus[uids[protected]] = 0.0
        return


class TyphoidVaccine(ss.VaccinationWithWaning):
    """
    Typhoid Vaccine with Waning Immunity.
    
    Efficacy can vary over time based on waning parameters.
    Implements both initial vaccination and booster doses.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.define_pars(
            booster_prob=0.5,
            dose_interval=1.0,  # in years
            age_pars={'min_age': 5, 'max_age': 60},
            debug=False
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def apply(self, sim):
        vaccinated_uids = super().apply(sim)
        # Additional logic for waning immunity can be added here if necessary
        return vaccinated_uids


# -- Base Test
class BaseTest(ss.BaseScreening):
    """
    Base class for screening interventions.
    
    By default, it finds chronic typhoid carriers and administers diagnostics.
    
    Args:
        prob_t         (float or array-like): Probability of eligible people being tested each timestep
        prob_tp        (float or array-like): Probability of a test being positive given infection
        eligibility    (callable or ss.uids): Eligibility criteria for testing
        eligibility_kwargs (dict): Additional arguments for the eligibility callable
        product        (ss.Product or str): Diagnostic product to administer
        label          (str): Name of the screening strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, product=None, label=None, **kwargs):
        super().__init__(prob_t=prob_t, prob_tp=prob_tp, eligibility=eligibility,
                         eligibility_kwargs=eligibility_kwargs, product=product, label=label, **kwargs)
        self.define_pars(
            prob_t=prob_t,
            prob_tp=prob_tp,
            eligibility=eligibility,
            eligibility_kwargs=eligibility_kwargs
        )
        self.define_states(
            ss.State('tested', label='Tested'),
            ss.State('positive', label='Positive Test'),
            ss.FloatArr('ti_tested', label='Time Tested'),
            ss.FloatArr('ti_positive', label='Time Positive')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('new_positive', dtype=int, label='New Positives', scale=True)
        self.results += ss.Result('new_tested', dtype=int, label='New Tested', scale=True)
        self.results += ss.Result('positivity', dtype=float, label='Test Positivity', scale=False)
        return

    def check_eligibility(self, sim, **kwargs):
        """ Default eligibility: chronic carriers who haven't been tested yet """
        chronic_uids = sim.people.typhoid.chronic.uids
        untested_uids = ~sim.people.tested.uids
        eligible_uids = chronic_uids.intersect(untested_uids)
        return eligible_uids

    def step(self):
        """ Perform the screening step """
        tested_uids = self.deliver()
        positive_uids = tested_uids.intersect(sim.people.typhoid.infected.uids)
        
        # Update states
        self.people.tested[positive_uids] = True
        self.people.positive[positive_uids] = True
        self.people.ti_tested[positive_uids] = sim.t.now('year')
        self.people.ti_positive[positive_uids] = sim.t.now('year')
        
        # Update results
        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(positive_uids)
        self.results['positivity'][sim.ti] = sc.safe_divide(len(positive_uids), len(tested_uids))
        
        return tested_uids


# -- Treatments
class AcuteTreatment(ss.BaseTreatment):
    """
    Treat acute (symptomatic) typhoid cases.
    
    Applies the InfectiousnessRedux product to reduce shedding.
    
    Args:
        prob (float or array-like): Probability of eligible acute cases receiving treatment each timestep
        eligibility (callable or ss.uids): Eligibility criteria for treatment
        product (ss.Product or str): Treatment product to administer
        label (str): Name of the treatment strategy
        kwargs (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob=1.0, eligibility=None, product=None, label=None, **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob=prob,
            eligibility=eligibility
        )
        self.define_states(
            ss.State('treated', label='Treated'),
            ss.FloatArr('ti_treated', label='Time Treated')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_treated', dtype=int, label='Number Treated', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: Acute cases who haven't been treated yet """
        acute_uids = sim.people.typhoid.acute.uids
        untreated_uids = ~sim.people.treated.uids
        eligible_uids = acute_uids.intersect(untreated_uids)
        return eligible_uids

    def apply_treatment(self, sim, uids):
        """ Apply the treatment product """
        self.product.administer(sim, uids)
        sim.people.treated[uids] = True
        sim.people.ti_treated[uids] = sim.t.now('year')
        return

    def step(self):
        """ Perform the treatment step """
        treated_uids = self.deliver()
        if len(treated_uids):
            self.apply_treatment(sim, treated_uids)
            self.results['n_treated'][sim.ti] = len(treated_uids)
        else:
            self.results['n_treated'][sim.ti] = 0
        return treated_uids


class InfectionClearance(ss.BaseTreatment):
    """
    Clears an infected individual's Typhoid infection. 

    Applies the InfectiousnessClearance product to remove infectiousness and reset infection states.

    Args:
        prob (float or array-like): Probability of eligible infected individuals receiving clearance each timestep
        eligibility (callable or ss.uids): Eligibility criteria for clearance
        product (ss.Product or str): Clearance product to administer
        label (str): Name of the clearance strategy
        kwargs (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob=1.0, eligibility=None, product=None, label=None, **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob=prob,
            eligibility=eligibility
        )
        self.define_states(
            ss.State('treated', label='Treated for Clearance'),
            ss.FloatArr('ti_treated', label='Time Treated for Clearance')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_treated', dtype=int, label='Number Treated for Clearance', scale=True)
        self.results += ss.Result('n_cleared', dtype=int, label='Number Cleared', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: Infected individuals """
        infected_uids = sim.people.typhoid.infected.uids
        eligible_uids = infected_uids
        return eligible_uids

    def apply_clearance(self, sim, uids):
        """ Apply the clearance product """
        self.product.administer(sim, uids)
        sim.people.treated[uids] = True
        sim.people.ti_treated[uids] = sim.t.now('year')
        sim.diseases.typhoid.clear_cleared_cases(uids)
        self.results['n_cleared'][sim.ti] = len(uids)
        return

    def step(self):
        """ Perform the clearance step """
        treated_uids = self.deliver()
        if len(treated_uids):
            self.apply_clearance(sim, treated_uids)
            self.results['n_treated'][sim.ti] = len(treated_uids)
        else:
            self.results['n_treated'][sim.ti] = 0
            self.results['n_cleared'][sim.ti] = 0
        return treated_uids


class VaccinationWithWaning(ss.BaseVaccination):
    """
    Handle vaccination with waning immunity.
    
    Implements initial vaccination and booster doses based on configurable parameters.
    
    Args:
        prob (float or array-like): Probability of eligible individuals receiving vaccination each timestep
        booster_prob (float or array-like): Probability of receiving a booster dose after the initial vaccination
        dose_interval (float): Time interval (in years) between initial vaccination and booster dose
        eligibility (callable or ss.uids): Eligibility criteria for vaccination
        age_pars (dict): Age parameters with 'min_age' and 'max_age' keys
        label (str): Name of the vaccination strategy
        product (ss.Product or str): Vaccine product to administer
        kwargs (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob=0.1, booster_prob=0.5, dose_interval=1.0,
                 eligibility=None, age_pars={'min_age': 5, 'max_age': 60},
                 product=None, label=None, debug=False, **kwargs):
        super().__init__(prob=prob, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob=prob,
            booster_prob=booster_prob,
            dose_interval=dose_interval,
            age_pars=age_pars,
            debug=debug
        )
        self.define_states(
            ss.State('vaccinated', label='Vaccinated'),
            ss.FloatArr('ti_vaccinated', label='Time Vaccinated'),
            ss.FloatArr('a_vaccinated', label='Age at Vaccination'),
            ss.FloatArr('ti_to_booster', label='Time to Booster'),
            ss.FloatArr('n_doses', label='Number of Doses')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.pars.booster_prob is None:
            self.pars.booster_prob = 0.0
        self.results += ss.Result('vaccinations', dtype=int, label='Vaccinations Administered', scale=True)
        self.results += ss.Result('boosters', dtype=int, label='Boosters Administered', scale=True)
        if self.debug:
            self.results += ss.Result('immunity', dtype=float, label='Acquired Immunity')
        return

    def check_eligibility(self, sim):
        """ Eligibility based on age """
        eligible_uids = self.age_eligibility(sim)
        return eligible_uids

    def step(self):
        """ Perform the vaccination step """
        vaccinated_uids = self.deliver()
        newly_vaccinated = len(vaccinated_uids)
        if newly_vaccinated:
            self.people.vaccinated[vaccinated_uids] = True
            self.people.ti_vaccinated[vaccinated_uids] = sim.t.now('year')
            self.people.a_vaccinated[vaccinated_uids] = sim.people.age[vaccinated_uids]
            self.people.n_doses[vaccinated_uids] += 1
            self.people.ti_to_booster[vaccinated_uids] = self.pars.dose_interval
            self.results['vaccinations'][sim.ti] = newly_vaccinated

        # Handle boosters
        if self.pars.booster_prob > 0.0:
            eligible_boosters = self.people.vaccinated.uids.intersect(
                self.people.n_doses == 1).uids
            booster_uids = self.coverage_dist.set(p=self.pars.booster_prob).filter(eligible_boosters)
            if len(booster_uids):
                self.people.ti_vaccinated[booster_uids] = sim.t.now('year')
                self.people.n_doses[booster_uids] += 1
                self.people.ti_to_booster[booster_uids] = np.inf  # Reset booster timer
                self.results['boosters'][sim.ti] = len(booster_uids)
                # Apply booster vaccine effects
                self.product.administer(self.sim, booster_uids)
        else:
            self.results['boosters'][sim.ti] = 0

        if self.debug:
            self.results['immunity'][sim.ti] = self.sim.diseases.typhoid.immunity_acquired.mean()

        return vaccinated_uids


# -- Environmental Interventions
class SheddingReduction(ss.Intervention):
    """
    Reduces shedding into the environment, representing sanitation improvements.
    
    Applies the InfectiousnessRedux product to reduce environmental shedding rates.
    
    Args:
        prob_t         (float or array-like): Probability of eligible individuals receiving shedding reduction each timestep
        eligibility    (callable or ss.uids): Eligibility criteria for shedding reduction
        product        (ss.Product or str): Shedding reduction product to administer
        label          (str): Name of the shedding reduction strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob_t=0.1, eligibility=None, product=None, label='SheddingReduction', **kwargs):
        super().__init__(prob_t=prob_t, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob_t=prob_t,
            eligibility=eligibility
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_reductions', dtype=int, label='Shedding Reductions Applied', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: Infected individuals shedding into the environment """
        shedding_uids = sim.people.typhoid.infected.uids
        eligible_uids = shedding_uids
        return eligible_uids

    def step(self):
        """ Apply shedding reduction """
        reduced_uids = self.deliver()
        if len(reduced_uids):
            self.product.administer(sim, reduced_uids)
            self.results['n_reductions'][sim.ti] = len(reduced_uids)
        else:
            self.results['n_reductions'][sim.ti] = 0
        return reduced_uids


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduces the frequency of environmental exposures, representing behavioral or policy changes.
    
    Applies a multiplier to the exposure rate parameter.
    
    Args:
        prob_t         (float or array-like): Probability of eligible individuals modifying exposure each timestep
        eligibility    (callable or ss.uids): Eligibility criteria for exposure reduction
        product        (ss.Product or str): Exposure reduction product to administer
        label          (str): Name of the exposure reduction strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob_t=0.1, eligibility=None, product=None, label='EnvironmentalExposureReduction', **kwargs):
        super().__init__(prob_t=prob_t, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob_t=prob_t,
            eligibility=eligibility
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_exposure_reductions', dtype=int, label='Exposure Reductions Applied', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: Individuals exposed to the environment """
        exposed_uids = sim.people.exposed_env.uids
        eligible_uids = exposed_uids
        return eligible_uids

    def step(self):
        """ Apply exposure reduction """
        reduced_exposures = self.deliver()
        if len(reduced_exposures):
            self.product.administer(sim, reduced_exposures)
            self.results['n_exposure_reductions'][sim.ti] = len(reduced_exposures)
        else:
            self.results['n_exposure_reductions'][sim.ti] = 0
        return reduced_exposures


class EnvironmentalCleanup(ss.Intervention):
    """
    Cleans up the environment to reduce pathogen load.
    
    Directly reduces the concentration of pathogens in the environment.
    
    Args:
        prob_t         (float or array-like): Probability of environmental cleanup being applied each timestep
        effectiveness  (float): Effectiveness of the cleanup (e.g., proportion of pathogens removed)
        label          (str): Name of the environmental cleanup strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob_t=0.1, effectiveness=0.5, label='EnvironmentalCleanup', **kwargs):
        super().__init__(prob_t=prob_t, label=label, **kwargs)
        self.define_pars(
            prob_t=prob_t,
            effectiveness=effectiveness
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_cleanups', dtype=int, label='Environmental Cleanups Applied', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: High pathogen load in the environment """
        high_load_uids = sim.environmental_pool.high pathogen_load.uids
        eligible_uids = high_load_uids
        return eligible_uids

    def step(self):
        """ Apply environmental cleanup """
        cleanup_uids = self.deliver()
        if len(cleanup_uids):
            sim.environmental_pool.cfu_conc[cleanup_uids] *= (1 - self.pars.effectiveness)
            self.results['n_cleanups'][sim.ti] = len(cleanup_uids)
        else:
            self.results['n_cleanups'][sim.ti] = 0
        return cleanup_uids


class EnvironmentalSeasonality(ss.Intervention):
    """
    Modulates environmental pathogen load based on seasonal patterns.
    
    Adjusts pathogen concentration seasonally to reflect environmental conditions.
    
    Args:
        pattern        (ss.Pattern): Seasonal modulation pattern
        label          (str): Name of the seasonal modulation strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, pattern=None, label='EnvironmentalSeasonality', **kwargs):
        super().__init__(label=label, **kwargs)
        self.define_pars(pattern=pattern)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('seasonal_cfu', dtype=float, label='Seasonal CFU Modulation', scale=False)
        return

    def step(self):
        """ Apply seasonal modulation """
        if self.pars.pattern is not None:
            seasonal_effect = self.pars.pattern(sim.t.now('year'))
            sim.environmental_pool.cfu_conc *= seasonal_effect
            self.results['seasonal_cfu'][sim.ti] = seasonal_effect
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Applies a trapezoidal modulation pattern to environmental pathogen load.
    
    Implements increasing, maintaining, and decreasing phases of pathogen concentration.
    
    Args:
        ramp_up_years  (float): Number of years to ramp up pathogen concentration
        plateau_years  (float): Number of years to maintain pathogen concentration
        ramp_down_years(float): Number of years to ramp down pathogen concentration
        peak_multiplier(float): Maximum multiplier during the plateau phase
        label          (str): Name of the trapezoidal modulation strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, ramp_up_years=1.0, plateau_years=2.0, ramp_down_years=1.0,
                 peak_multiplier=2.0, label='EnvironmentalTrapezoidalModulation', **kwargs):
        super().__init__(label=label, **kwargs)
        self.define_pars(
            ramp_up_years=ramp_up_years,
            plateau_years=plateau_years,
            ramp_down_years=ramp_down_years,
            peak_multiplier=peak_multiplier
        )
        self.current_phase = 'ramp_up'
        self.years_in_phase = 0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('modulation_multiplier', dtype=float, label='Seasonal Modulation Multiplier', scale=False)
        return

    def step(self):
        """ Apply trapezoidal modulation """
        p = self.pars
        if self.current_phase == 'ramp_up':
            multiplier = 1 + (p.peak_multiplier - 1) * (self.years_in_phase / p.ramp_up_years)
            self.years_in_phase += 1
            if self.years_in_phase >= p.ramp_up_years:
                self.current_phase = 'plateau'
                self.years_in_phase = 0
        elif self.current_phase == 'plateau':
            multiplier = p.peak_multiplier
            self.years_in_phase += 1
            if self.years_in_phase >= p.plateau_years:
                self.current_phase = 'ramp_down'
                self.years_in_phase = 0
        elif self.current_phase == 'ramp_down':
            multiplier = p.peak_multiplier - (p.peak_multiplier - 1) * (self.years_in_phase / p.ramp_down_years)
            self.years_in_phase += 1
            if self.years_in_phase >= p.ramp_down_years:
                self.current_phase = 'ramp_up'
                self.years_in_phase = 0
        else:
            multiplier = 1.0  # Default
    
        # Apply the multiplier to environmental pathogen load
        sim.environmental_pool.cfu_conc *= multiplier
        self.results['modulation_multiplier'][sim.ti] = multiplier
        return


# -- Behavioral Interventions
class BehavioralChange(ss.Intervention):
    """
    Represents behavioral changes that affect susceptibility and transmission.
    
    Applies a multiplier to both relative susceptibility and transmission rates.
    
    Args:
        prob_t         (float or array-like): Probability of eligible individuals modifying behavior each timestep
        eligibility    (callable or ss.uids): Eligibility criteria for behavioral change
        product        (ss.Product or str): Behavioral change product to administer
        label          (str): Name of the behavioral change strategy
        kwargs         (dict): Additional keyword arguments passed to ss.Module
    """
    def __init__(self, prob_t=0.1, eligibility=None, product=None, label='BehavioralChange', **kwargs):
        super().__init__(prob_t=prob_t, eligibility=eligibility, product=product, label=label, **kwargs)
        self.define_pars(
            prob_t=prob_t,
            eligibility=eligibility
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_behavioral_changes', dtype=int, label='Behavioral Changes Applied', scale=True)
        return

    def check_eligibility(self, sim):
        """ Eligibility: Individuals who can change behavior """
        behavioral_uids = sim.people.can_change_behavior.uids
        eligible_uids = behavioral_uids
        return eligible_uids

    def apply_behavioral_change(self, sim, uids):
        """ Apply the behavioral change product """
        self.product.administer(sim, uids)
        sim.people.behavior_changed[uids] = True
        sim.people.ti_behavior_changed[uids] = sim.t.now('year')
        return

    def step(self):
        """ Perform the behavioral change step """
        changed_uids = self.deliver()
        if len(changed_uids):
            self.apply_behavioral_change(sim, changed_uids)
            self.results['n_behavioral_changes'][sim.ti] = len(changed_uids)
        else:
            self.results['n_behavioral_changes'][sim.ti] = 0
        return changed_uids