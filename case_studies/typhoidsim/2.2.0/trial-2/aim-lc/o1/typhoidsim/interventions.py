"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (eg, campaign that finds eligible people) and also products.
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
__all__ += [
    'shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
    'environmental_seasonality', 'environmental_trapezoidal_modulation',
]
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += [
    'infectiousness_redux', 'infectiousness_clearence', 'blocking_vaccine',
    'typhoid_vaccine'
]


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    For instance, Infectiousness is constant throughout the acute duration and is
    determined TAI (Typhoid Acute Infectiousness). This is mediated by the
    product's treatment multiplier when an individual seeks treatment.
    For an agent who sought and received treatment,
    from treatment day to the end of the stage, its new infectiousness level is
    I(Acute) = TAI * product treatment multiplier

    The basic mechanics of this treatment are:
    - (1) Identify newly eligible acute agents who would seek treatment today,
    - (2) Among those, decide who actually receives treatment,
    - (3) Administer the product (reduce infectiousness),
    - (4) Count how many people receive treatment.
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
        self.results += ss.Result(self.name, 'n_treated', sim.t.npts, dtype=int)
        return

    def step(self):
        sim = self.sim
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results.n_treated[sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep.
        """
        # If no custom eligibility function is set, default to acute agents
        # who intend to seek treatment today.
        # Only agents in the acute stage of infection
        acute_uids = (sim.people.typhoid.acute).uids
        # Those who would seek treatment today
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic)

    This is expected to use the "infectiousness_clearence" product, which
    effectively zeroes out the agent's infectiousness over time.

    Basic mechanics:
    - (1) Identify newly infected agents and ongoing treatments,
    - (2) Administer product to new & existing patients,
    - (3) Check if infection is fully cleared, reset relevant states,
    - (4) Count how many started and continued treatment.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated',      sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'n_started_tr',   sim.t.npts, dtype=int)
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated   = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results.n_started_tr[sim.ti] = newly_treated
        self.results.n_treated[sim.ti]    = all_treated

        # Check if any patients fully cleared the infection
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in [
                "ti_prepatent", "ti_acute", "ti_seek_trtment",
                "ti_subclinical", "ti_chronic", "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            sim.people.typhoid.statesdict["recovered"][cleared_uids]       = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids]    = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids]  = sim.ti + 1
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Return new patients plus old (still under treatment) patients
        """
        infected_uids = (sim.people.typhoid.infected).uids
        under_treatment = self.treated.uids
        untreated = (~self.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
       prob_t  (float) : Probability of testing an eligible person
       prob_tp (float) : Probability of a test returning positive if infected
       eligibility (callable/arr) : If callable, must accept (sim), else array of UIDs
       eligibility_kwargs (dict)  : passed to the eligibility function if callable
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
        self.results += ss.Result(self.name, 'new_positive', sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'new_tested',   sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'positivity',   sim.t.npts, dtype=float)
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

        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids]    = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results.new_tested[sim.ti]    = len(tested_uids)
        self.results.new_positive[sim.ti]  = len(tested_pos_uids)
        self.results.positivity[sim.ti]    = sc.safedivide(self.results.new_positive[sim.ti],
                                                           self.results.new_tested[sim.ti])
        return tested_uids

    def check_still_positive(self, sim):
        # Agents no longer infected lose "positive" status
        formerly_infected = (~sim.people.typhoid.infected).uids
        self.positive[formerly_infected] = False
        return

    def check_eligibility(self, sim):
        """ Default eligibility: do not retest the same person. """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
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
    Environmental or behavioral WASH-type intervention base class.

    The default step(in) does nothing but can be overridden by child classes.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy
        self.efficacy  =  None
        self.end       =  None
        self.time      =  None
        self.ti        =  0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results += ss.Result(self.name, 'efficacy',       sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value',sim.t.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def step(self):
        """ By default, do nothing unless overridden. """
        pass

    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def _get_target_val_arr(self, sim, idx):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr[idx])
        return val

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
        target_attr[idx] = val
        return


class shedding_reduction(WASH):
    """
    Simulate sanitation interventions, e.g. latrines, sewage disposal, that
    reduce the daily shedding amounts from infected agents.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','shedding_rate']
        self.target_baseline = super()._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(sim, (1.0 - self.efficacy)*self.target_baseline)
            self.results.efficacy[sim.ti]         = self.efficacy
            self.results.effective_value[sim.ti]  = (1.0 - self.efficacy)*self.target_baseline
            self.ti += 1
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the frequency of exposure events from environment to people.
    Interventions might be e.g. vendor inspections or irrigation changes.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','pars','transmission','exposure2env_rate','lam']
        self.target_baseline = super()._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(sim, (1.0 - self.efficacy)*self.target_baseline)
            self.results.efficacy[sim.ti]         = self.efficacy
            self.results.effective_value[sim.ti]  = (1.0 - self.efficacy)*self.target_baseline
            self.ti += 1
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Reduces environment-to-people transmission by scaling the environment's
    relative transmissibility factor.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','rel_trans']
        self.target_baseline = super()._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        self.efficacy = 0.0
        self.results.effective_value[sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        self._set_target_val_par(sim, self.efficacy*self.target_baseline)
        self.results.efficacy[sim.ti]         = self.efficacy
        self.results.effective_value[sim.ti]  = self.efficacy*self.target_baseline
        return


class environmental_cleanup(WASH):
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','sv','cfu_conc']
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_val_arr(sim, sim.ti-1)
            r_val = (1.0 - efficacy)*val
            super()._set_target_val_arr(sim, sim.ti-1, r_val)
            self.results.efficacy[self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Reduces dose or exposure amount for each agent (e.g. modest handwashing
    or basic hygiene).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','rel_sus']
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_baseline(sim)
            super()._set_target_val_par(sim, (1.0 - efficacy)*val)
            self.results.efficacy[self.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increase the environment's CFU level as a function of season.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)

        self.results += ss.Result(self.name, 'seasonal_cfu', len(self.time),
                                  dtype=float)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            val = (sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] *
                   sim.demographics['environmentalpool'].pars.volume)
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] = (
                val + seasonal_cfu
            ) / sim.demographics['environmentalpool'].pars.volume
            self.results.seasonal_cfu[self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness (e.g., partial antibiotic treatment).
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
    Gradually lowers an agent’s infectiousness at each timestep until it
    can become zero.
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
        clearence = (sim.people.typhoid.infectiousness[uids] *
                     (self.pars.clearence_rate / day2year) * sim.dt)
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that delivers a vaccine that provides partial immunity
    which then wanes over time.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None,
                 age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.eligibility = self.age_eligibility
        self.vaccinated  = ss.BoolArr('vaccinated')
        self.t_vaccinated= ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated= ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster= ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses     = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        dt = sim.pars.dt
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))
        if self.debug:
            self.results += ss.Result(self.name, 'immunity',
                                      shape=(sim.t.npts, sim.pars.n_agents),
                                      dtype=float, label="Acquired Immunity")
        return

    def age_eligibility(self, sim):
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        module = sim.diseases.typhoid
        t_vaccinated  = self.t_vaccinated[uids]
        a_vaccinated  = self.a_vaccinated[uids]
        max_immunity  = module.imm_peak(a_vaccinated)
        fixed_immunity= module.imm_fixed_dur(a_vaccinated)
        decay         = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated,
                                                fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def step(self):
        sim = self.sim
        vaccinated_uids = self.vaccinated.uids
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti]
            is_eligible = self.check_eligibility(sim)
            is_eligible_not_vax = is_eligible & (~self.vaccinated)

            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids]     = True
                self.t_vaccinated[new_accept_uids]   = sim.year
                self.a_vaccinated[new_accept_uids]   = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids]        = 1
                self.t_to_booster[new_accept_uids]   = self.dose_interval

            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                is_eligible_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                self.t_vaccinated[new_booster_uids]   = sim.year
                self.a_vaccinated[new_booster_uids]   = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids]   = np.inf
                self.n_doses[new_booster_uids]       += 1

            vaccinated_uids = self.vaccinated.uids

        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = (
            1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]
        )
        if self.debug:
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return vaccinated_uids


# Additional example of a Product
class blocking_vaccine(ss.Product):
    """
    An acquisition-blocking vaccine that modifies the agent's
    susceptibility level. If leaky, partial protection is applied
    each exposure; if not leaky, there's a chance the agent is fully protected.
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
            # With probability (efficacy), agent is fully protected
            n = len(uids)
            success = np.random.binomial(1, 1 - self.pars.efficacy, n)
            people.typhoid.rel_sus[uids] *= success
        return


class typhoid_vaccine(ss.Vx):
    """
    Typhoid vaccine that modifies 'rel_sus' to represent acquired protection.
    This is a simpler variant of the vaccination block that can operate as leaky (partial)
    or all-or-nothing.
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
            # Probability that the vaccine "takes" is efficacy
            n = len(uids)
            success = np.random.binomial(1, 1 - self.pars.efficacy, n)
            people.typhoid.rel_sus[uids] *= success
        return


# End of refactored code