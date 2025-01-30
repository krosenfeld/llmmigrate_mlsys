Below is a refactored version of the original Typhoid code. The main changes are:  
• The Intervention “apply()” methods have been renamed to “step()”.  
• References to sim.ti and sim.year have been replaced with self.ti and self.sim.t.now('year'), respectively.  
• When looking up dt or npts, references to sim.pars.dt or sim.npts have been replaced with self.sim.t.dt or self.sim.t.npts.  
• Validation within init_pre() remains, but other library-internal changes (such as how results are initialized) have been adapted to match the starsim structure.  

Everything else—functionality, structure, style—remains as close to the original code as possible.

--------------------------------------------------------------------------------

"typhoid_interventions.py"

--------------------------------------------------------------------------------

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

    Usually uses the "infectiousness_redux" product. 
    The basic steps:
      1) Identify new candidates: acute agents who are untreated but who
         seek/accept treatment on this timestep
      2) Treat them, reducing their shedding
      3) Store how many are treated on each timestep
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.define_results(
            ss.Result('n_treated', dtype=int, scale=True, label='Number treated')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self):
        sim = self.sim
        ti = self.ti

        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[ti] = newly_treated
        return

    def get_eligible(self):
        sim = self.sim
        # Only acute
        acute_uids = (sim.people.typhoid.acute).uids
        # People scheduled to seek treatment on this timestep
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == self.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection, e.g. with
    an antibiotic. Intended to work with an "infectiousness_clearence"
    product that continuously reduces CFUs to zero. Once CFUs reach zero,
    the agent is forcibly moved to 'recovered'.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')

        self.define_results(
            ss.Result('n_treated',     dtype=int, label='Treated', scale=True),
            ss.Result('n_started_tr',  dtype=int, label='Started treatment', scale=True)
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self):
        sim = self.sim
        ti = self.ti

        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti]    = all_treated

        # Check if the product has cleared infection for these
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect(
            (sim.people.typhoid.infectiousness < 0).uids
        )
        if len(cleared_uids):
            # Zero out infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            # Clear out states
            for state in ["prepatent","acute","subclinical","chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in ["ti_prepatent","ti_acute","ti_seek_trtment",
                          "ti_subclinical","ti_chronic","ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            # Mark recovered
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = ti + 1
            # Recount stats
            sim.people.typhoid.update_results()
        return

    def get_eligible(self):
        sim = self.sim
        infected_uids = (sim.people.typhoid.infected).uids
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find chronic carriers, test them at some probability,
    produce positives with prob_tp if actually infected, store results.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)

        self.tested    = ss.BoolArr('tested', default=False)
        self.positive  = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')

        self.define_results(
            ss.Result('new_positive', dtype=int,   scale=True, label='New Positive'),
            ss.Result('new_tested',   dtype=int,   scale=True, label='New Tested'),
            ss.Result('positivity',   dtype=float, scale=False,label='Positivity')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        ti = self.ti

        # Remove positives for those no longer infected
        noninfecteds = (~sim.people.typhoid.infected).uids
        self.positive[noninfecteds] = False

        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)

        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = ti
        self.ti_positive[tested_pos_uids] = ti

        self.results.new_tested[ti]   = len(tested_uids)
        self.results.new_positive[ti] = len(tested_pos_uids)
        self.results.positivity[ti]   = sc.safedivide(
            self.results.new_positive[ti],
            self.results.new_tested[ti]
        )
        return

    def check_eligibility(self, ):
        sim = self.sim
        # By default, test chronic carriers only once
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        sim = self.sim
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility) and self.eligibility_kwargs is None:
            return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental interventions

class WASH(ss.Intervention):
    """
    Base class for environmental interventions. Timed from "start" to "start+dur".
    The "time" array can track day-by-day usage if needed. 
    Subclasses handle which parameter is changed.
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.target_baseline = None
        self.target_attr_path = None
        self.define_results(
            ss.Result('efficacy',       dtype=float, scale=False, label='Intervention efficacy'),
            ss.Result('effective_value',dtype=float, scale=False, label='Effective parameter value')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        if isinstance(self.efficacy_pattern, (int,float)):
            # Convert to a Pattern
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy':self.efficacy_pattern})

        # Create an array of times to step through (in sim's dt units)
        steps = int(np.round(self.dur/self.sim.t.dt))+1
        self.time = np.arange(steps)*self.sim.t.dt
        return

    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        val = getattr(attr, self.target_attr_path[-1])
        return val

    def _get_target_val_arr(self, sim, idx):
        """
        If the target is an array, fetch the idx-th entry
        """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return attr[self.target_attr_path[-1]][idx]

    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def _set_target_val_arr(self, sim, idx, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        arr = attr[self.target_attr_path[-1]]
        arr[idx] = val
        return

    def step(self):
        sim = self.sim
        ti = self.ti
        year = sim.t.now('year')

        if year < self.start or not len(self.time):
            # No effect. Just store baseline in results
            if self.target_baseline is not None:
                self.results.effective_value[ti] = self.target_baseline
            return

        ind = min(ti, len(self.time)-1) # Protective indexing
        self.efficacy = self.efficacy_pattern(self.time[ind]) if self.efficacy_pattern is not None else 0.0
        self.results.efficacy[ti] = self.efficacy

        # By default just store the baseline as the effective_value
        self.results.effective_value[ti] = self.target_baseline
        return


class shedding_reduction(WASH):
    """
    E.g. latrines or sewage disposal improvements.
    Lowers the daily shedding rate in the environment module.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        ti = self.ti
        if self.ti < len(self.time) and self.sim.t.now('year') >= self.start:
            newval = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(self.sim, newval)
            self.results.effective_value[ti] = newval
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the # of exposures from environment -> agent
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','pars','transmission','exposure2env_rate','lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        ti = self.ti
        if self.ti < len(self.time) and self.sim.t.now('year') >= self.start:
            newval = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(self.sim, newval)
            self.results.effective_value[ti] = newval
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Adjust a 'rel_trans' parameter in environment, for trapezoid or other patterns.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        ti = self.ti
        if self.ti < len(self.time) and self.sim.t.now('year') >= self.start:
            # This pattern is typically not "1.0 - e", but e is the factor directly
            newval = self.efficacy * self.target_baseline
            self._set_target_val_par(self.sim, newval)
            self.results.effective_value[ti] = newval
        return


class environmental_cleanup(WASH):
    """
    A one-time or repeated partial reset of environment CFU concentration.
    Typically you'd set self.time to daily increments if you want repeated calls.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','sv','cfu_conc']
        return

    def step(self):
        super().step()
        ti = self.ti
        if ti < len(self.time) and self.sim.t.now('year') >= self.start:
            # Suppose we store the environment at index = ti-1
            idx = max(0, ti-1)
            val = self._get_target_val_arr(self.sim, idx)
            newval = (1.0 - self.efficacy)*val
            self._set_target_val_arr(self.sim, idx, newval)
            self.results.efficacy[ti] = self.efficacy
        return


class behavioral_change(WASH):
    """
    E.g. washing hands or vegetables. Reduces agent's relative susceptibility
    by a factor of (1-efficacy).
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        super().step()
        ti = self.ti
        if ti < len(self.time) and self.sim.t.now('year') >= self.start:
            newval = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(self.sim, newval)
            self.results.efficacy[ti] = self.efficacy
        return


class environmental_seasonality(ss.Intervention):
    """
    Another approach to environment changes: each step, add some seasonal CFUs.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti_local = 0
        self.define_results(
            ss.Result('seasonal_cfu', dtype=float, scale=True, label='Seasonal CFUs')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        steps = int(np.round(self.dur/sim.t.dt))+1
        self.time = np.arange(steps)*sim.t.dt
        return

    def step(self):
        sim = self.sim
        ti = self.ti
        year = sim.t.now('year')
        if year < self.start or self.ti_local >= len(self.time):
            return

        seasonal_cfu = self.pattern(self.time[self.ti_local])
        self.ti_local += 1

        # Manipulate environment
        envpool = sim.demographics['environmentalpool']
        oldval = envpool.sv.cfu_conc[max(0, ti-1)]
        total = oldval*envpool.pars.volume + seasonal_cfu
        envpool.sv.cfu_conc[max(0, ti-1)] = total/envpool.pars.volume

        self.results.seasonal_cfu[ti] = seasonal_cfu
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    For acute infections: multiply the person's infectiousness by some factor <1.0.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.define_pars(
            multiplier = 0.5
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        sim.people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    An antibiotic that "clears" infection over time by reducing CFUs.
    Called each step for the relevant patients.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.define_pars(
            clearence_rate = 0.2
        )
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def administer(self, sim, uids):
        # We remove (clearence_rate / day2year)*sim.t.dt fraction
        # of their current CFUs each step
        fraction = (self.pars.clearence_rate/day2year)*sim.t.dt
        delta = fraction*sim.people.typhoid.infectiousness[uids]
        sim.people.typhoid.infectiousness[uids] -= delta
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    Deliver a vaccine that modifies typhoid "acquired immunity" in the people object,
    with partial waning. In each step, if new people are eligible for a first
    or booster dose, vaccinate them; we then update their immunity each step.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None,
                 age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob   = sc.promotetoarray(booster_prob)
        self.dose_interval  = dose_interval
        self.age_pars       = ss.Pars(age_pars)
        self.debug = debug

        self.coverage_dist = ss.bernoulli(p=0)
        self.eligibility   = self.age_eligibility

        self.vaccinated    = ss.BoolArr('vaccinated')
        self.t_vaccinated  = ss.FloatArr('t_vaccinated',  default=np.nan)
        self.a_vaccinated  = ss.FloatArr('a_vaccinated',  default=np.nan)
        self.t_to_booster  = ss.FloatArr('t_to_booster',  default=np.nan)
        self.n_doses       = ss.FloatArr('n_doses',       default=0.0)

        if self.debug:
            # For debugging, record everyone's immunity each step
            pass
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        dt = sim.t.dt
        # Booster prob must match shape of self.prob
        self.booster_prob = self.booster_prob*np.ones_like(self.prob)
        if self.debug:
            self.define_results(
                ss.Result('immunity', shape=(sim.t.npts, sim.pars.n_agents), dtype=float,
                          auto_plot=False, label='Acquired Immunity')
            )
        return

    def step(self):
        sim = self.sim
        ti = self.ti
        year = sim.t.now('year')

        if year < self.start_year or year> self.end_year:
            # But still update immunity
            vacc_uids = self.vaccinated.uids
            self.update_acquired_immunity(vacc_uids)
            return

        # Decrement time to booster
        still_waiting = self.t_to_booster > 0.0
        self.t_to_booster[still_waiting] -= sim.t.dt

        # Probability for coverage or booster
        # Usually, timepoints was created in RoutineDelivery base class
        # so we can find which index we are at
        ix = sc.findinds(self.timepoints, ti)
        if not len(ix):
            vacc_uids = self.vaccinated.uids
            self.update_acquired_immunity(vacc_uids)
            return
        ix = ix[0]
        prob = self.prob[ix]
        bprob= self.booster_prob[ix]

        # First doses
        is_eligible = self.check_eligibility()
        not_vacc     = (~self.vaccinated).uids
        is_eligible  = is_eligible.uids.intersect(not_vacc)
        self.coverage_dist.set(p=prob)
        new_accept_uids = self.coverage_dist.filter(is_eligible)
        if len(new_accept_uids):
            self.vaccinated[new_accept_uids] = True
            self.t_vaccinated[new_accept_uids] = year
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids] = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval

        # Boosters
        if bprob>0:
            # People with 1 dose, whose t_to_booster<=0
            booster_eligible = (self.vaccinated & (self.n_doses==1) & (self.t_to_booster<=0.0)).uids
            self.coverage_dist.set(p=bprob)
            new_booster_uids = self.coverage_dist.filter(booster_eligible)
            self.t_vaccinated[new_booster_uids] = year
            self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
            self.t_to_booster[new_booster_uids] = np.inf
            self.n_doses[new_booster_uids] += 1

        # Update immunity for all vaccinated
        vacc_uids = self.vaccinated.uids
        self.update_acquired_immunity(vacc_uids)
        # Then lightly apply disease model changes
        sim.diseases.typhoid.rel_sus[vacc_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vacc_uids]

        # Optionally record
        if self.debug:
            self.results.immunity[ti,:] = sim.diseases.typhoid.immunity_acquired[:]
        return

    def age_eligibility(self):
        sim = self.sim
        min_age = self.age_pars.min_age
        max_age = self.age_pars.max_age
        cond = (sim.people.age>=min_age) & (sim.people.age<max_age)
        return cond

    def update_acquired_immunity(self, uids):
        sim = self.sim
        module = sim.diseases.typhoid

        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]

        # The disease has relevant subfunctions
        max_immunity   = module.imm_peak(a_vax)
        fixed_immunity = module.imm_fixed_dur(a_vax)
        decay          = module.imm_waning_time(a_vax)

        this_year = sim.t.now('year')
        # box_exponential(t, t0, fixed, decay) => fraction
        fraction = tyum.box_exponential(
            this_year, t_vax, fixed_immunity, decay
        )
        module.immunity_acquired[uids] = np.clip(max_immunity*fraction, a_min=0.0, a_max=1.0)
        return


class blocking_vaccine(ss.Product):
    """
    Simple "blocking" vaccine that can either scale the agent's susceptibility
    by (1-efficacy) if leaky, or 0 if the vaccine "takes" in that agent,
    with probability efficacy.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.define_pars(
            efficacy = 1.0,
            leaky    = True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # "All or nothing" approach
            vals = np.random.binomial(1, 1.0-self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= vals
        return


class typhoid_vaccine(ss.Vx):
    """
    Another style: "typhoid vaccine" that changes the disease's
    rel_sus array by an efficacy factor. If leaky, scale rel_sus by (1-efficacy).
    If not leaky, 1-efficacy fraction get full protection, the rest get none.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.define_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # All-or-nothing
            block = np.random.binomial(1, 1.0-self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= block
        return
