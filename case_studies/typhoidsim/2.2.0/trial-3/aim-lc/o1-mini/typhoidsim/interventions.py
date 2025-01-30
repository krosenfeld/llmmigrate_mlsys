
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
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which results in an effective reduction or blocking in shedding,
    by reducing an agent's infectiousness level.

    For instance, Infectiousness is constant throughout the acute duration and is
    determined TAI (Typhoid Acute Infectiousness). This is mediated by the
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
        self.treated = ss.BoolArr('treated')
        self.results += ss.Result('n_treated', dtype=int, label='Number Treated Today')
        return

    def init_pre(self):
        super().init_pre()
        self.initialized = True
        return

    def step(self):
        sim = self.sim
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.t.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        acute_uids = sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class InfectionClearence(ss.Intervention):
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
    - 1. Treat new candidates AND patients under treatment
    - 2. Count how many people receive treatment today and how many NEW started treatment today
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results += ss.Result('n_treated', dtype=int, label="Number Treated Today")
        self.results += ss.Result('n_started_tr', dtype=int, label="Number Started Treatment Today")
        return

    def init_pre(self):
        super().init_pre()
        self.initialized = True
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.t.ti] = newly_treated
        self.results['n_treated'][sim.t.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in [
                "prepatent",
                "acute",
                "subclinical",
                "chronic",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed to die
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.t.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.t.ti + 1
            # Count again
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and old patients.
        """
        # TODO: use self.eligibility
        # Only agents experience the acute stage of infection
        infected_uids = sim.people.typhoid.infected.uids

        # Those who are under treatment
        under_treatment = sim.people.infection_clearence.treated.uids
        untreated = (~sim.people.infection_clearence.treated).uids

        # and still are in the acute stage
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
        prob_t              (float)        : probability of eligible people (chronic) being selected to receive a test
        prob_tp             (float)        : probability of tested people who are infected receiving a positive diagnosis (true positive)
        eligibility         (inds/callable): indices OR callable that returns inds
        eligibility_kwargs  (dict)         : keyword arguments passed to eligibilty() if eligibility is a function/callable with the signature eligibility(sim, **eligibility_kwargs)
        kwargs              (dict)         : passed to Intervention()
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Given that a person is being tested, probability of testing positive
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        self.results += ss.Result('new_positive', dtype=int, label="New Positive Cases")
        self.results += ss.Result('new_tested', dtype=int, label="Newly Tested Individuals")
        self.results += ss.Result('positivity', dtype=float, label="Test Positivity Rate")
        return

    def init_pre(self):
        super().init_pre()
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Of those who were tested and are infected
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))

        # Decide whether the test actually comes back positive
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.t.ti
        self.ti_positive[tested_pos_uids] = sim.t.ti
        self.results['new_tested'][sim.t.ti] = len(tested_uids)
        self.results['new_positive'][sim.t.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.t.ti] = sc.safedivide(self.results['new_positive'][sim.t.ti], self.results['new_tested'][sim.t.ti])
        return tested_uids

    def check_still_positive(self, sim):
        # Reset if no longer infected
        infected_uids = (~sim.people.typhoid.infected).uids
        self.positive[infected_uids] = False
        return

    def check_eligibility(self, sim):
        """ Default eligibility: do not test the same person more than once """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            # Assume self.eligibility is an array of uids
            return self.eligibility


# -- Environmental interventions
class SheddingReduction(ss.Intervention):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        self.results['n_treated'][sim.t.ti] = 0  # Placeholder if needed

        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Apply the efficacy multiplier to shedding rate
            shedding_rate = self._get_target_val_arr(sim, sim.t.ti - 1)
            adjusted_shedding_rate = (1.0 - efficacy) * shedding_rate
            self._set_target_val_par(sim, adjusted_shedding_rate)
            self.results['n_treated'][sim.t.ti] = len(self.sim.people.typhoid.infected.uids)  # Example
            return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Results in a reduction in frequency of exposure due to interventions such as
    dietary changes, crop irrigation, health inspections of food vendors.
    
    Efficacy for this intervention is a multiplier on # exposures. This means
    that if we want to reduce the n_exposure rate by half throughout the
    simulation, we have to apply the reduction at a single point in time, because
    this intervention modifies the model/module parameter.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Apply the efficacy multiplier to exposure rate
            exposure_rate = self._get_target_val_arr(sim, sim.t.ti - 1)
            adjusted_exposure_rate = (1.0 - efficacy) * exposure_rate
            self._set_target_val_par(sim, adjusted_exposure_rate)
            self.results['n_treated'][sim.t.ti] = len(self.sim.people.typhoid.infected.uids)  # Example
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Results in a reduction of the relative exposure to the environment
    due to crop irrigation, health inspections of food vendors.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Apply the efficacy multiplier to relative susceptibility
            rel_sus = self._get_target_val_arr(sim, sim.t.ti - 1)
            adjusted_rel_sus = (1.0 - efficacy) * rel_sus
            self._set_target_val_par(sim, adjusted_rel_sus)
            self.results['efficacy'][sim.t.ti] = efficacy
            return


class EnvironmentalCleanup(ss.Intervention):
    """
    Cleans up environmental contamination by reducing CFU concentrations.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            target_pool = sim.demographics.environmentalpool.sv.cfu_conc
            target_pool -= efficacy
            target_pool = np.clip(target_pool, a_min=0.0, a_max=None)
            self.results['n_treated'][sim.t.ti] = len(sim.people.typhoid.infected.uids)  # Example
        return


class BehavioralChange(ss.Intervention):
    """
    Simulates reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy for this intervention
    is a multiplier on the dose.
    
    In starsim, behavioral changes will be represented by a reduction in each
    agent's relative susceptibility and transmissibility.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Reduce susceptibility and transmissibility
            susceptible_agents = sim.people.typhoid.recovered == False
            sim.diseases.typhoid.rel_sus[susceptible_agents] *= (1 - efficacy)
            sim.diseases.typhoid.rel_trans *= (1 - efficacy)
            self.results['efficacy'][sim.t.ti] = efficacy
            return


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearence(ss.Product):
    """
    Reduction in infectiousness. This product is applied to chronic cases and results 
    in a clearing of infectiousness over time.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # Fraction of infectiousness cleared per timestep
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self):
        super().init_pre()
        self.initialized = True
        return

    def administer(self, sim, uids):
        """
        Apply clearence rate to the infectiousness of specified uids.
        """
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.pars.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection, if the level is 1.0, it can acquire the infection -- also
    depends on other factors.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine to the requested uids.
        """
        people.typhoid.rel_sus[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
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
        leaky (bool): whether the vaccine is leaky or not
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the vaccine effect to the population.
        """
        if self.pars.leaky:
            # Reduce susceptibility by a fraction
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Vaccinate individuals with probability equal to efficacy
            vaccinated = ss.bernoulli(p=self.pars.efficacy).filter(uids)
            people.typhoid.rel_sus[vaccinated] = 0.0
        return
