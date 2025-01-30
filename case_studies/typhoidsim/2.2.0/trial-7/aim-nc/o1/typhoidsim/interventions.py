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
    Treat acute (symptomatic) subjects. Uses a product (e.g., "infectiousness_redux")
    to reduce or block shedding. Mechanism outlined in the docstring.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)

        # For starsim 2.2.0, define our Bernoulli sampler, arrays, and results store
        self.coverage_dist = ss.Bernoulli()  
        self.treated = None  # will become a bool array in initialize()
        self.results = {}    # for storing timeseries

    def initialize(self, sim):
        """
        Prepare arrays and timeseries before the simulation starts.
        """
        super().initialize(sim)
        self.treated = np.zeros(sim.n_agents, dtype=bool)
        self.results['n_treated'] = np.zeros(sim.npts, dtype=int)
        return

    def apply(self, sim):
        """
        Called each timestep. Find new candidates, see who accepts treatment, and administer product.
        """
        new_candidates = self.get_eligible(sim)

        # Sample coverage for new candidates
        self.coverage_dist.p = self.prob
        coverage_sample = self.coverage_dist.rvs(len(new_candidates))
        receive_uids = new_candidates[coverage_sample]

        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes newly acute agents
        who decide to seek treatment today.
        """
        # For now, we ignore self.eligibility logic, but it can be plugged in here if needed
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, possibly via
    a product like "infectiousness_clearence". Mechanism outlined
    in docstring. 
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = None  # bool array
        self.results = {}

    def initialize(self, sim):
        """
        Prepare arrays and results tracking.
        """
        super().initialize(sim)
        self.treated = np.zeros(sim.n_agents, dtype=bool)
        self.results['n_treated'] = np.zeros(sim.npts, dtype=int)
        self.results['n_started_tr'] = np.zeros(sim.npts, dtype=int)
        return

    def apply(self, sim):
        """
        Called each timestep: find new patients, plus those under treatment, and administer the product.
        """
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        # Administer product to new patients and existing ones
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset states
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Return (newly infected, old_patients) as separate sets of UIDs.
        """
        infected_uids = (sim.people.typhoid.infected).uids

        # Who is already under treatment?
        under_treatment_uids = np.where(self.treated)[0]
        under_treatment = ss.uids(under_treatment_uids)
        untreated_uids = np.where(~self.treated)[0]
        untreated = ss.uids(untreated_uids)

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier. Probability parameters
    for test coverage (prob_t) and true positive detection (prob_tp) are used
    to determine testing outcomes.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility  # either uids or callable
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.Bernoulli()
        self.test_dist = ss.Bernoulli()

        # Will become boolean arrays after initialize()
        self.tested = None
        self.positive = None
        self.ti_tested = None
        self.ti_positive = None

        self.results = {}

    def initialize(self, sim):
        """
        Prepare arrays and results tracking prior to the simulation.
        """
        super().initialize(sim)
        self.tested = np.zeros(sim.n_agents, dtype=bool)
        self.positive = np.zeros(sim.n_agents, dtype=bool)
        self.ti_tested = np.full(sim.n_agents, np.nan)
        self.ti_positive = np.full(sim.n_agents, np.nan)

        self.results['new_positive'] = np.zeros(sim.npts, dtype=int)
        self.results['new_tested'] = np.zeros(sim.npts, dtype=int)
        self.results['positivity'] = np.zeros(sim.npts, dtype=float)

        # Default eligibility if none is provided
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def apply(self, sim):
        """
        Main logic each timestep: check eligibility, apply coverage distribution,
        test outcomes, and record results.
        """
        self.check_still_positive(sim)

        eligible_uids = self._eligibility(sim)
        self.coverage_dist.p = self.prob_t
        tested_mask = self.coverage_dist.rvs(len(eligible_uids))
        tested_uids = eligible_uids[tested_mask]

        # Of those tested, see which are infected
        infected_uids = (sim.people.typhoid.infected).uids
        # Intersection
        possible_pos = np.intersect1d(infected_uids, tested_uids)
        are_pos_uids = ss.uids(possible_pos)

        # Decide if test truly returns positive
        self.test_dist.p = self.prob_tp
        test_pos_mask = self.test_dist.rvs(len(are_pos_uids))
        tested_pos_uids = are_pos_uids[test_pos_mask]

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(
            self.results['new_positive'][sim.ti],
            self.results['new_tested'][sim.ti]
        )
        return tested_uids

    def check_still_positive(self, sim):
        """
        Reset 'positive' if no longer infected.
        """
        not_infected_uids = (~sim.people.typhoid.infected).uids
        self.positive[not_infected_uids] = False
        return

    def check_eligibility(self, sim):
        """
        Default eligibility: do not test the same person more than once. 
        Focus on chronic carriers.
        """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        """
        If self.eligibility is a callable, call it. Otherwise assume it is a list/array of UIDs.
        """
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    Generic environmental intervention base class. Uses a "pattern" to regulate
    efficacy over a specified duration. 
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None

        self.results = {}

    def initialize(self, sim):
        super().initialize(sim)

        # If not specified, set start/end from sim parameters
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']

        # Create a time array for the pattern
        self.time = sc.inclusiverange(0, self.dur, sim.dt)

        self.results['efficacy'] = np.zeros(sim.npts, dtype=float)
        self.results['effective_value'] = np.zeros(sim.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self, sim):
        """
        Drill down into nested attributes to find the baseline quantity targeted.
        """
        attr = sim
        for name in self.target_attr_path[:-1]:
            attr = getattr(attr, name)
        return getattr(attr, self.target_attr_path[-1])

    def _set_target_val_par(self, sim, val):
        """
        Drill down into nested attributes to set a single parameter or scalar.
        """
        attr = sim
        for name in self.target_attr_path[:-1]:
            attr = getattr(attr, name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def apply(self, sim):
        """
        Logic each timestep: if current year is within the active window, apply
        the current efficacy to the target baseline.
        """
        # By default, track the baseline for reference
        self.results['effective_value'][sim.ti] = self.target_baseline if self.target_baseline is not None else 0.0

        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]

            new_val = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val_par(sim, new_val)

            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = new_val

            self.ti += 1
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions that reduce the daily shedding rate.
    """

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the frequency of exposure (lambda) to contaminated sources.
    """

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Modifies relative environmental transmission using a trapezoidal or other
    user-defined pattern function over time.
    """

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        self.efficacy = 0.0
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)  # pattern mapping day → efficacy
            self.ti += 1
        new_val = self.efficacy * self.target_baseline
        self._set_target_val_par(sim, new_val)
        self._update_results(sim)
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = self.efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    Cleanup intervention that directly lowers cfu_conc each step it is active.
    """

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Example: we interpret cfu_conc as an array with time index sim.ti-1
            val = sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1]
            reduced_val = (1.0 - efficacy) * val
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] = reduced_val
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates a reduction in exposure amount due to behavior change, e.g.
    hand washing, cooking practices, etc.
    """

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = self.target_baseline
            new_val = (1.0 - efficacy) * val
            self._set_target_val_par(sim, new_val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


# Environmental modulation
class environmental_seasonality(ss.Intervention):
    """
    Adds extra CFUs to the environment each step according to a seasonal pattern.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti = 0
        self.results = {}

    def initialize(self, sim):
        super().initialize(sim)
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']

        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results['seasonal_cfu'] = np.zeros(len(self.time), dtype=float)
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            # Sample from the pattern
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]

            # Add the CFU to the environment
            val = (sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] *
                   sim.demographics['environmentalpool'].pars.volume)
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] = (val + seasonal_cfu) / sim.demographics['environmentalpool'].pars.volume

            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduces infectiousness for acute cases.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Gradually clears infectiousness at a given rate.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)

    def initialize(self, sim):
        super().initialize(sim)
        return

    def administer(self, sim, uids):
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A routine-delivery vaccination intervention that can include booster doses,
    applies a product that modifies acquired immunity in TyphoidSim.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.Bernoulli()
        self.vaccinated = None
        self.t_vaccinated = None
        self.a_vaccinated = None
        self.t_to_booster = None
        self.n_doses = None
        self.debug = debug
        if self.debug:
            self.results = {}

    def initialize(self, sim):
        super().initialize(sim)
        n_agents = sim.n_agents

        self.booster_prob = self.booster_prob * np.ones_like(self.prob)
        self.vaccinated = np.zeros(n_agents, dtype=bool)
        self.t_vaccinated = np.full(n_agents, np.nan)
        self.a_vaccinated = np.full(n_agents, np.nan)
        self.t_to_booster = np.full(n_agents, np.nan)
        self.n_doses = np.zeros(n_agents, dtype=float)

        if self.debug:
            self.results['immunity'] = np.zeros((sim.npts, n_agents), dtype=float)
        return

    def age_eligibility(self, sim):
        """
        Check whether individuals are old enough (and not too old) for the vaccine.
        """
        return (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)

    def update_acquired_immunity(self, sim, uids):
        """
        Compute post-vaccination immune levels, which wane over time.
        """
        module = sim.diseases.typhoid
        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]

        max_imm = module.imm_peak(a_vax)
        fix_imm = module.imm_fixed_dur(a_vax)
        decay = module.imm_waning_time(a_vax)

        module.immunity_acquired[uids] = np.clip(
            max_imm * tyum.box_exponential(sim.year, t_vax, fix_imm, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def apply(self, sim):
        """
        Each time step, see who gets the first dose or booster,
        then update acquired immunity accordingly.
        """
        vaccinated_uids = np.where(self.vaccinated)[0]

        if self.start_year <= sim.year <= self.end_year:
            # Decrement booster timers
            need_booster = self.t_to_booster > 0
            self.t_to_booster[need_booster] -= sim.dt

            # Current coverage probability
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            p = self.prob[ti]

            # First-dose eligibility
            is_eligible = self.check_eligibility(sim)  # by age
            never_vaccinated = np.where((is_eligible) & (~self.vaccinated))[0]

            # Sample coverage for first dose
            self.coverage_dist.p = p
            coverage_first = self.coverage_dist.rvs(len(never_vaccinated))
            new_accept_uids = never_vaccinated[coverage_first]

            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Booster eligibility
            booster_p = self.booster_prob[ti]
            if booster_p > 0.0:
                # Who can get a booster?
                can_boost = np.where(
                    (self.vaccinated) &
                    (self.n_doses == 1) &
                    (self.t_to_booster <= 0)
                )[0]
                self.coverage_dist.p = booster_p
                coverage_booster = self.coverage_dist.rvs(len(can_boost))
                new_booster_uids = can_boost[coverage_booster]

                if len(new_booster_uids):
                    self.t_vaccinated[new_booster_uids] = sim.year
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf
                    self.n_doses[new_booster_uids] += 1

            vaccinated_uids = np.where(self.vaccinated)[0]

        # Update immunity 
        self.update_acquired_immunity(sim, vaccinated_uids)

        # This line demonstrates how acquired immunity might feed back into rel_sus
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            self.results['immunity'][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return vaccinated_uids


# Example "blocking vaccine"
class blocking_vaccine(ss.Product):
    """
    An acquisition-blocking vaccine that modifies susceptibility once administered.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A "leaky" (or take) vaccine that modifies rel_sus. 
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # If the vaccine does *not* leak, some fraction are fully protected
            fully_protected = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= fully_protected
        return