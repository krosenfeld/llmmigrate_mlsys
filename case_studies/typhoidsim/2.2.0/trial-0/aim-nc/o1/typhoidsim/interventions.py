Below is an example of how you might refactor this code for starsim v2.2.0. Most of the logic and structure are unchanged; the main differences are the replacement of init_pre() with initialize(), apply() with apply_step(), and use of Bernoulli(...) and .sample(...) instead of bernoulli(...) and .filter(...). Where relevant, the old ss.Result(...) calls have been replaced with time-series style storage (e.g., ss.TimeSeries), but the indexing with sim.ti and sim.npts is preserved for minimal disruption. If your actual upgrade path differs (e.g., additional changes to how results or states are stored), adapt accordingly.

--------------------------------------------------------------------------------
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# Interventions
# Diagnostics
__all__ = ['base_test']
# Treatments applied to people
__all__ += ['acute_treatment', 'infection_clearence', 'vaccination_with_waning']
# Interventions applied to the environment or environmental transmission
__all__ += [
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
]
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['behavioral_change']
# Products
__all__ += [
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        # In starsim v2.2.0, use Bernoulli(...) rather than bernoulli(...)
        self.coverage_dist = ss.Bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        # In v2.2.0, consider a dictionary or other structure for results
        self.results = {}
        return

    def initialize(self, sim):
        super().initialize(sim)
        # Replace old ss.Result(...) usage with something like ss.TimeSeries(...)
        self.results['n_treated'] = ss.TimeSeries(name='n_treated', length=sim.npts, dtype=int)
        self.initialized = True
        return

    def apply_step(self, sim):
        new_candidates = self.get_eligible(sim)
        # In v2.2.0, sample(...) replaces filter(...)
        receive_uids = self.coverage_dist.sample(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep.
        """
        # Only agents experiencing the acute stage of infection
        acute_uids = (sim.people.typhoid.acute).uids
        # Those who would seek treatment today
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, using the
    "infectiousness_clearence" product.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results = {}
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.results['n_treated'] = ss.TimeSeries(name='n_treated', length=sim.npts, dtype=int)
        self.results['n_started_tr'] = ss.TimeSeries(name='n_started_tr', length=sim.npts, dtype=int)
        self.initialized = True
        return

    def apply_step(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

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
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death if this patient was supposed die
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
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep (new plus continuing).
        """
        infected_uids = (sim.people.typhoid.infected).uids

        # Those who are under treatment
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        # Old and new
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.Bernoulli(p=self.prob_t)
        self.test_dist = ss.Bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        self.results = {}
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.results['new_positive'] = ss.TimeSeries(name='new_positive', length=sim.npts, dtype=int)
        self.results['new_tested'] = ss.TimeSeries(name='new_tested', length=sim.npts, dtype=int)
        self.results['positivity'] = ss.TimeSeries(name='positivity', length=sim.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def apply_step(self, sim):
        # Drop positives if no longer infected
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.sample(eligible_uids)
        # Of those tested and infected
        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.sample(are_pos_uids)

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
        # Reset if no longer infected
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def check_eligibility(self, sim):
        """ Default eligibility: do not test the same person more than once"""
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:  # Assume self.eligibility is an array of uids
            return self.eligibility


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    An environmental intervention that targets factors in transmission.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
        self.results = {}
        return

    def initialize(self, sim):
        # Replace init_pre with initialize
        super().initialize(sim)
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results['efficacy'] = ss.TimeSeries(name='efficacy', length=sim.npts, dtype=float)
        self.results['effective_value'] = ss.TimeSeries(name='effective_value', length=sim.npts, dtype=float)
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)

    def _get_target_val_arr(self, sim, idx):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr[idx])

    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def _set_target_val_arr(self, sim, idx, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        target_attr_obj = getattr(attr, target_attr)
        target_attr_obj[idx] = val
        return

    def apply_step(self, sim):
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(sim)
            self.ti += 1
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions (latrines, sewage) to reduce shedding.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'pars',
            'transmission',
            'shedding_rate',
        ]
        self.target_baseline = super()._get_target_baseline(sim)
        return

    # The rest is handled by WASH's apply_step


class environmental_exposure_reduction(WASH):
    """
    Reduces frequency of exposure (dietary changes, inspections, etc.).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = [
            'diseases',
            'typhoid',
            'pars',
            'transmission',
            'exposure2env_rate',
            'lam',
        ]
        self.target_baseline = super()._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Results in a reduction of the relative exposure to the environment.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'pars',
            'transmission',
            'rel_trans',
        ]
        self.target_baseline = super()._get_target_baseline(sim)
        return

    def apply_step(self, sim):
        self.efficacy = 0.0
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        self._set_target_val_par(sim, self.efficacy * self.target_baseline)
        self._update_results(sim)
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = self.efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    Simulates environmental cleaning (e.g., removing CFU from water, surfaces).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'sv',
            'cfu_conc',
        ]
        return

    def apply_step(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_val_arr(sim, sim.ti - 1)
            r_val = (1.0 - efficacy) * val
            super()._set_target_val_arr(sim, sim.ti - 1, r_val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates reduction in exposure amount due to behavioral changes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        return

    def apply_step(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_baseline(sim)
            super()._set_target_val_par(sim, (1.0 - efficacy) * val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


# Environmental modulation
class environmental_seasonality(ss.Intervention):
    """
    Use the mechanism of interventions to increase the CFU in the environment (seasonality).
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = {}
        return

    def initialize(self, sim):
        super().initialize(sim)
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results['seasonal_cfu'] = ss.TimeSeries(name='seasonal_cfu', length=len(self.time), dtype=float)
        self.initialized = True
        return

    def apply_step(self, sim):
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            val = (
                sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti - 1]
                * sim.demographics['environmentalpool'].pars.volume
            )
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti - 1] = (
                val + seasonal_cfu
            ) / sim.demographics['environmentalpool'].pars.volume
            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness (e.g. for acute cases).
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Clears infectiousness gradually via a specified rate.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)
        return

    def initialize(self, sim):
        super().initialize(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        clearence = (
            sim.people.typhoid.infectiousness[uids]
            * (self.pars.clearence_rate / day2year)
            * sim.dt
        )
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning.
    """

    def __init__(
        self,
        *args,
        booster_prob=0.0,
        dose_interval=None,
        label=None,
        age_pars=None,
        debug=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.Bernoulli(p=0)  # placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = {}
        return

    def initialize(self, sim):
        super().initialize(sim)
        dt = sim.pars.dt
        # Ensure booster_prob aligns in shape with self.prob
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))
        if self.debug:
            self.results['immunity'] = ss.TimeSeries(
                name='immunity', length=(sim.npts, sim.pars["n_agents"]), dtype=float
            )
        return

    def age_eligibility(self, sim):
        is_eligible = (
            (sim.people.age >= self.age_pars.min_age)
            & (sim.people.age < self.age_pars.max_age)
        )
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(
            max_immunity
            * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0,
            a_max=1.0,
        )
        return

    def apply_step(self, sim):
        vaccinated_uids = self.vaccinated.uids
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti]
            is_eligible = self.check_eligibility(sim)
            is_eligible_not_vax = (is_eligible) & ~(self.vaccinated)
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.sample(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Booster
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                is_eligible_booster = (
                    self.vaccinated
                    & (self.n_doses == 1)
                    & (self.t_to_booster <= 0.0)
                )
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.sample(is_eligible_booster)
                self.t_vaccinated[new_booster_uids] = sim.year
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

            vaccinated_uids = self.vaccinated.uids

        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = (
            1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]
        )

        if self.debug:
            self.results["immunity"][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated.uids


class blocking_vaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that modifies 'susceptibility level'.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= (
            self.pars.efficacy * people.typhoid.immunity[uids]
        )
        return


class typhoid_vaccine(ss.Vx):
    """
    A vaccine product that affects the probability of infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # With 'all-or-nothing' protection
            people.typhoid.rel_sus[uids] *= np.random.binomial(
                1, 1 - self.pars.efficacy, len(uids)
            )
        return

--------------------------------------------------------------------------------

Notes on key changes for starsim v2.2.0 in this refactor:
• init_pre(...) renamed to initialize(...).  
• apply(...) renamed to apply_step(...).  
• bernoulli(...) replaced by Bernoulli(...), and .filter(...) replaced by .sample(...).  
• Result(...) replaced by TimeSeries(...) (or a similar data structure) and stored in self.results[...] instead of overloading with +=.  
• The rest of the code is left structurally and stylistically the same, to maintain behavior.  

If your actual starsim 2.2.0 API differs (e.g., different method names or states management), you may need to adapt these replacements accordingly.