"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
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

    This is expected to use the "infectiousness_redux" product, which
    results in a reduction or blocking in shedding for acute cases.

    Basic mechanics:
    - Find newly acute individuals who are supposed to seek treatment today;
      treat them (reduce infectiousness).
    - Keep track of how many were treated each timestep.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            module=self.name,
            name='n_treated',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label='Number Treated'
        )
        self.initialized = True
        return

    def step(self):
        """ Step: deliver treatment to newly acute individuals who seek treatment. """
        super().step()
        sim = self.sim
        ti = self.t.ti

        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)

        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[ti] = newly_treated
        return

    def get_eligible(self):
        """
        Get candidates for treatment on this timestep. This includes newly
        acute patients who are supposed to seek care today.
        """
        sim = self.sim
        # By default, ignore self.eligibility for brevity -- user can supply a custom function if desired
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == self.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears a Typhoid infection from agents.

    Uses "infectiousness_clearence" product, which reduces or
    clears shedding each timestep. Once an agent's infectiousness
    falls below zero, they're marked as recovered.

    The typical usage is to keep giving the product so long as
    the agent is infected.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            module=self.name,
            name='n_treated',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label='Treated This Step'
        )
        self.results += ss.Result(
            module=self.name,
            name='n_started_tr',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label='Started Treatment'
        )
        self.initialized = True
        return

    def step(self):
        """ Step: identify newly infected and old patients, administer product, and check clearance. """
        super().step()
        sim = self.sim
        ti = self.t.ti

        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        # Administer to new & ongoing patients
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti] = all_treated

        # Check if any patients fully cleared infection
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset states
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for time_state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[time_state][cleared_uids] = np.nan

            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = ti + 1

            # Update typhoid counters after clearance
            sim.people.typhoid.update_results()

        return

    def get_eligible(self):
        sim = self.sim
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids
        untreated = (~self.treated).uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, test chronic carriers exactly once. Users can supply
    custom logic in "eligibility" or pass in a fixed array of agent indices.

    prob_t: Probability that an eligible agent is tested
    prob_tp: Probability that a tested infected agent tests positive (true positive)
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)

        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            module=self.name,
            name='new_positive',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label='Tested Positive'
        )
        self.results += ss.Result(
            module=self.name,
            name='new_tested',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label='Tested'
        )
        self.results += ss.Result(
            module=self.name,
            name='positivity',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label='Positivity'
        )
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        """ Step: test eligible agents. """
        super().step()
        sim = self.sim
        ti = self.t.ti

        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = ti
        self.ti_positive[tested_pos_uids] = ti

        self.results.new_tested[ti] = len(tested_uids)
        self.results.new_positive[ti] = len(tested_pos_uids)
        self.results.positivity[ti] = sc.safedivide(self.results.new_positive[ti], self.results.new_tested[ti])
        return

    def check_still_positive(self):
        """ Reset positivity if agent is no longer infected. """
        sim = self.sim
        not_infected_uids = (~sim.people.typhoid.infected).uids
        self.positive[not_infected_uids] = False
        return

    def check_eligibility(self, *args, **kwargs):
        # Default: do not test the same person more than once
        sim = self.sim
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        sim = self.sim
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            # assume self.eligibility is an array of UIDs
            return self.eligibility


# -- Generic WASH/environment classes
class WASH(ss.Intervention):
    """
    An environmental intervention that modifies a target attribute over time,
    e.g. shedding rate or CFU concentration. The 'efficacy_pattern' can be a
    constant or a function (e.g. a Pattern object) that returns how much of
    a reduction or multiplier is applied on each timestep.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']

        # Create our local time array
        # i.e. if dur=5 yrs and dt=1.0 => 6 time points [0..5]
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)

        self.results += ss.Result(
            module=self.name,
            name='efficacy',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label='Intervention Efficacy'
        )
        self.results += ss.Result(
            module=self.name,
            name='effective_value',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label='Effective Param Value'
        )

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy pattern specified.')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': float(self.efficacy_pattern)})

        return

    def step(self):
        """ Step: default WASH logic, reduce/increase target param after start time. """
        super().step()
        sim = self.sim
        ti = self.t.ti

        self.results.effective_value[ti] = self.target_baseline
        current_year = sim.t.now('year')
        if current_year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val(sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(ti)
            self.ti += 1
        return

    def _update_results(self, ti):
        self.results.efficacy[ti] = self.efficacy
        self.results.effective_value[ti] = (1.0 - self.efficacy)*self.target_baseline
        return

    def _get_target_baseline(self, sim):
        attr = sim
        for subattr in self.target_attr_path[:-1]:
            attr = getattr(attr, subattr)
        final_key = self.target_attr_path[-1]
        return getattr(attr, final_key)

    def _set_target_val(self, sim, val):
        attr = sim
        for subattr in self.target_attr_path[:-1]:
            attr = getattr(attr, subattr)
        final_key = self.target_attr_path[-1]
        setattr(attr, final_key, val)
        return


class shedding_reduction(WASH):
    """
    E.g. latrines, sewage disposal improvements. Reduces daily shedding rate.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # For example: sim.demographics.environmentalpool.pars.transmission.shedding_rate
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    E.g. checks or behavioral changes reduce the # of exposures to environment per agent.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # e.g. sim.diseases.typhoid.pars.transmission.exposure2env_rate.lam
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Like a WASH but uses a different formula for combining the pattern with
    the baseline. Example: set the param to pattern * baseline rather than
    (1 - pattern)*baseline in step().
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        sim = self.sim
        ti = self.t.ti
        self.efficacy = 0.0
        self.results.effective_value[ti] = self.target_baseline
        current_year = sim.t.now('year')
        if current_year >= self.start and len(self.time):
            time_days = current_year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        self._set_target_val(sim, self.efficacy * self.target_baseline)
        self.results.efficacy[ti] = self.efficacy
        self.results.effective_value[ti] = self.efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    Periodically modifies the CFU array in an environment, e.g. subtract
    some portion from cfu_conc each step after the start date.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def step(self):
        super().step()
        sim = self.sim
        ti = self.t.ti
        current_year = sim.t.now('year')
        if current_year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Suppose cfu_conc is an array with length = sim.t.npts; reduce the previous day's value
            idx = ti - 1
            if idx >= 0:
                # cfu_conc is presumably an array [time], e.g. cfu_conc[ti]
                cfu_val = getattr(sim.demographics['environmentalpool'].sv, 'cfu_conc')[idx]
                new_val = (1.0 - efficacy)*cfu_val
                sim.demographics['environmentalpool'].sv.cfu_conc[idx] = new_val
            self.results.efficacy[ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    E.g. washing vegetables or hands, reduce rel_sus to environment.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = None  # Will be set below
        return

    def step(self):
        super().step()
        sim = self.sim
        ti = self.t.ti
        current_year = sim.t.now('year')
        if self.target_baseline is None:
            self.target_baseline = self._get_target_baseline(sim)
        if current_year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val(sim, (1.0 - efficacy)*self.target_baseline)
            self.results.efficacy[ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Another environment-based intervention: modifies the CFU in environment
    by adding a seasonal CFU term each step.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']

        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)

        self.results += ss.Result(
            module=self.name,
            name='seasonal_cfu',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label='Seasonal CFUs'
        )
        self.initialized = True
        return

    def step(self):
        super().step()
        sim = self.sim
        ti = self.t.ti
        current_year = sim.t.now('year')

        if current_year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]

            # e.g. take current cfu_conc at [ti-1], add seasonal, store in [ti-1]
            pool = sim.demographics['environmentalpool']
            idx = ti - 1
            if idx >= 0:
                vol = pool.pars.volume
                old_val = pool.sv.cfu_conc[idx] * vol
                pool.sv.cfu_conc[idx] = (old_val + seasonal_cfu)/vol

            self.results.seasonal_cfu[ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduces an agent's typhoid.infectiousness by a multiplier, e.g. 0.5.
    Applied to acute agents, typically.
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
    Lowers infectiousness at each timestep, e.g. by some fraction daily.
    Used by the infection_clearence intervention.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # degrade infectiousness by some fraction
        dt_yrs = sim.pars.dt
        daily_fraction = self.pars.clearence_rate / day2year
        clearence = sim.people.typhoid.infectiousness[uids] * daily_fraction * dt_yrs
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An example vaccination intervention with possible booster and time-based immunity.

    The 'dose_interval' is the time from 1st to booster dose.
    The 'prob' is the fraction who get the first dose each step, 'booster_prob' for booster.
    SIR-style immunity from the vaccine is updated each step in 'update_acquired_immunity()'.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        dt = sim.pars.dt
        # unify shapes with sim.t.npts, for example
        self.booster_prob = self.booster_prob * np.ones_like(self.prob)
        if self.debug:
            self.results += ss.Result(
                module=self.name,
                name='immunity',
                shape=(sim.t.npts, sim.pars['n_agents']),
                dtype=float,
                label='Acquired Immunity'
            )
        return

    def step(self):
        """ Step: vaccinate new cohorts, optionally give boosters, update immunity. """
        super().step()
        sim = self.sim
        ti = self.t.ti
        current_year = sim.t.now('year')

        # Only deliver between start and end
        if (current_year >= self.start_year) and (current_year <= self.end_year):

            # Decrease everyone's booster countdown
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.pars.dt

            # Find coverage fraction for first dose
            coverage_ind = sc.findinds(self.timepoints, ti)
            if len(coverage_ind):
                coverage_i = coverage_ind[0]
            else:
                coverage_i = None
            prob = 0.0
            if coverage_i is not None and coverage_i < len(self.prob):
                prob = self.prob[coverage_i]

            # Age-based eligibility for first dose
            is_eligible_not_vax = self._check_age_eligibility() & (~self.vaccinated)
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)

            # Vaccinate new acceptors
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = current_year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Possibly deliver boosters
            if coverage_i is not None and coverage_i < len(self.booster_prob):
                booster_prob = self.booster_prob[coverage_i]
            else:
                booster_prob = 0.0

            if booster_prob > 0.0:
                is_eligible_booster = (
                    self.vaccinated
                    & (self.n_doses == 1)
                    & (self.t_to_booster <= 0.0)
                )
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                self.t_vaccinated[new_booster_uids] = current_year
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

        # Update immunity
        vaccinated_uids = self.vaccinated.uids
        if len(vaccinated_uids):
            self.update_acquired_immunity(vaccinated_uids)

        # E.g. set rel_sus for these vaccinated agents
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug and ti < sim.t.npts:
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return

    def _check_age_eligibility(self):
        sim = self.sim
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', np.inf)
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible

    def update_acquired_immunity(self, uids):
        sim = self.sim
        # Example: do a time-based waning
        mod = sim.diseases.typhoid
        t_vacc = self.t_vaccinated[uids]
        a_vacc = self.a_vaccinated[uids]

        max_imm = mod.imm_peak(a_vacc)
        fix_imm = mod.imm_fixed_dur(a_vacc)
        decay = mod.imm_waning_time(a_vacc)

        current_year = sim.t.now('year')
        mod.immunity_acquired[uids] = np.clip(
            max_imm * tyum.box_exponential(
                current_year,
                t_vacc,
                fix_imm,
                decay
            ),
            a_min=0.0,
            a_max=1.0
        )
        return


class blocking_vaccine(ss.Product):
    """
    A "blocking" vaccine that reduces the probability of infection
    by modifying an agent's susceptibility. By default, 90% efficacy
    means the agent's chance of infection is 90% lower.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A vaccine that modifies typhoid.rel_sus. If 'leaky' is True,
    each exposure is reduced by 'efficacy'; if False, the vaccine
    "takes" with probability = efficacy and is fully protective.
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
            # For each agent, decide if vaccine "took" or not
            took = np.random.binomial(1, (1 - self.pars.efficacy), len(uids))
            people.typhoid.rel_sus[uids] *= took
        return