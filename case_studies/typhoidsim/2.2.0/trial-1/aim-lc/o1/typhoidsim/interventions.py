Below is a refactored version of the provided code. The main changes are:  
• Replaced apply(self, sim) with step(self) to match the new starsim convention for interventions.  
• Removed explicit sim parameters from method signatures; the sim object is accessed via self.sim.  
• Replaced references to sim.ti with self.ti or ti = self.ti.  
• Replaced references to sim.year with sim.t.now('year').  
• Updated the way results are declared (shape and timevec) to match the new library changes.  
• Retained virtually all other logic, structure, and names in order to preserve the original functionality and style.  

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


##############################################################################
# Diagnostics
##############################################################################
__all__  = ['base_test']

##############################################################################
# Treatments applied to people
##############################################################################
__all__ += [
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning'
]

##############################################################################
# Interventions applied to environment or environmental transmission
##############################################################################
__all__ += [
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation'
]

##############################################################################
# Interventions that change agent properties (besides direct drug treatments)
##############################################################################
__all__ += ['behavioral_change']

##############################################################################
# Products
##############################################################################
__all__ += [
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine'
]


##############################################################################
# ------------------ TREATMENTS ----------------------------------------------
##############################################################################
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects using a 'product' that reduces infectiousness.

    The basic mechanics of this treatment:
    1. Determine who is newly eligible and decide who accepts.
    2. Administer the product to new acceptors.
    3. Store how many were newly treated.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Create a result for the number treated per timestep
        npts = sim.t.npts
        self.results += ss.Result('n_treated',
                                  dtype=int,
                                  shape=npts,
                                  timevec=sim.t.timevec,
                                  scale=True,
                                  label='Number treated')

        return

    def step(self):
        sim = self.sim
        ti  = self.ti

        new_candidates = self.get_eligible()
        receive_uids   = self.coverage_dist.filter(new_candidates)
        newly_treated  = len(receive_uids)

        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[ti] = newly_treated
        return

    def get_eligible(self):
        """
        Get newly eligible candidates for treatment this step.
        By default, we look at agents in the 'acute' infection stage
        whose 'ti_seek_trtmnt' matches the current time.
        """
        sim = self.sim
        # If a custom eligibility function was defined, use that
        if callable(self.eligibility):
            return self.eligibility(sim)

        # Default: symptomatic acute agents who are scheduled to seek treatment now
        acute_uids        = sim.people.typhoid.acute.uids
        seeks_treatment   = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates    = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears Typhoid infection of all types (prepatent, acute, subclinical, chronic)
    via a 'product' that reduces infectiousness to zero over time.

    The basic mechanics of this treatment:
    1. Everyone who is infected is eligible (or can define a custom eligibility).
    2. The product is administered each step to newly infected (and continuing) patients.
    3. If the product reduces infectiousness below 0, the infection is cleared, resetting states.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        npts = sim.t.npts
        self.results += ss.Result('n_treated',
                                  dtype=int,
                                  shape=npts,
                                  timevec=sim.t.timevec,
                                  scale=True,
                                  label='Treated (today)')
        self.results += ss.Result('n_started_tr',
                                  dtype=int,
                                  shape=npts,
                                  timevec=sim.t.timevec,
                                  scale=True,
                                  label='Newly started treatment')
        return

    def step(self):
        sim = self.sim
        ti  = self.ti

        new_patients, old_patients  = self.get_eligible()
        newly_treated  = len(new_patients)
        all_treated    = newly_treated + len(old_patients)

        # Administer
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti]    = all_treated

        # Check if any were cleared
        treated_uids = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated_uids.intersect( (sim.people.typhoid.infectiousness < 0).uids )
        if len(cleared_uids):
            # Resetting states
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent","acute","subclinical","chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for timekey in ["ti_prepatent","ti_acute","ti_seek_trtment","ti_subclinical","ti_chronic","ti_dead"]:
                sim.people.typhoid.statesdict[timekey][cleared_uids] = np.nan

            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = ti + 1
            # Recompute any tallies
            sim.people.typhoid.update_results()
        return

    def get_eligible(self):
        """
        By default, everyone who is infected is eligible each step.
        We treat newly infected if they haven't yet been flagged as treated,
        plus continue to treat previously flagged patients who remain infected.
        """
        sim = self.sim
        if callable(self.eligibility):
            return self.eligibility(sim)

        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids  # old ongoing patients
        not_treated     = (~self.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(not_treated)
        return new_patients, old_patients


##############################################################################
# ------------------ DIAGNOSTIC ----------------------------------------------
##############################################################################
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier. People found infected may
    be flagged as tested/positive.

    Args:
         prob_t (float): Probability of a person (chronic) being tested if eligible.
         prob_tp (float): Probability of a tested infected person returning a positive test result.
         eligibility: array or callable that returns UIDs (by default, one-time test for chronic carriers).
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist     = ss.bernoulli(p=self.prob_tp)

        self.tested        = ss.BoolArr('tested', default=False)
        self.positive      = ss.BoolArr('positive', default=False)
        self.ti_tested     = ss.FloatArr('ti_tested')
        self.ti_positive   = ss.FloatArr('ti_positive')
        self.results       = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        npts = sim.t.npts
        self.results += ss.Result('new_positive', shape=npts, timevec=sim.t.timevec,
                                  dtype=int, label="New Positives")
        self.results += ss.Result('new_tested',   shape=npts, timevec=sim.t.timevec,
                                  dtype=int, label="New Tested")
        self.results += ss.Result('positivity',   shape=npts, timevec=sim.t.timevec,
                                  dtype=float, label="Test positivity fraction")
        # If no eligibility is provided, we supply a default
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        ti  = self.ti

        # Mark previously positive as negative if no longer infected
        self.check_still_positive()

        # Determine who is newly eligible
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        # Filter who is tested
        tested_uids = self.coverage_dist.filter(eligible_uids)
        n_tested    = len(tested_uids)

        # Among those tested, see who is infected
        infected_uids = sim.people.typhoid.infected.uids
        infected_and_tested = tested_uids.intersect(infected_uids)

        # Now see who returns positive
        tested_pos_uids = self.test_dist.filter(infected_and_tested)

        # Update states
        self.tested[tested_uids]   = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids]       = ti
        self.ti_positive[tested_pos_uids] = ti

        # Store results
        self.results.new_tested[ti]   = n_tested
        n_pos = len(tested_pos_uids)
        self.results.new_positive[ti] = n_pos
        self.results.positivity[ti]   = sc.safedivide(n_pos, n_tested)
        return

    def check_still_positive(self):
        """ Reset positivity if the agent is no longer actually infected """
        sim = self.sim
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def check_eligibility(self, *args, **kwargs):
        """ Default eligibility: untested chronic carriers only """
        sim = self.sim
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        """ Return whichever user-chosen eligibility is set """
        sim = self.sim
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            # If it's an array or None
            return self.eligibility


##############################################################################
# ------------------ ENVIRONMENTAL INTERVENTIONS -----------------------------
##############################################################################
class WASH(ss.Intervention):
    """
    A base environmental intervention that changes a single numeric parameter
    or attribute over a user-specified time interval. Typically used for
    water sanitation and hygiene interventions that reduce shedding or
    exposures.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern
        self.efficacy         = 0.0       # store current step efficacy
        self.end    = None
        self.ti     = 0
        self.time   = None

        self.target_baseline    = None  # baseline of the parameter
        self.target_attr_path   = None  # e.g. sim.demographics.environmentalpool.pars.transmission.shedding_rate
        self.results            = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # Convert to time array in sim time units
        # We'll evaluate pattern each step
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        # Create results for storing current efficacy, etc.
        npts = sim.t.npts
        self.results += ss.Result('efficacy',       dtype=float, shape=npts, timevec=sim.t.timevec, label='Intervention Efficacy')
        self.results += ss.Result('effective_value',dtype=float, shape=npts, timevec=sim.t.timevec, label='Effective value')
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy pattern specified.')
        if sc.isnumber(self.efficacy_pattern):
            # Convert to a simple pattern that returns a constant
            self.efficacy_pattern = Pattern(name='constant_efficacy', pars={'efficacy': self.efficacy_pattern})
        return

    def step(self):
        """
        Called each timestep; modifies the target attribute if time is in [start, start+dur].
        The actual attribute to be modified is stored in self.target_attr_path.
        """
        sim = self.sim
        ti  = self.ti
        self.results.efficacy[ti] = 0
        self.results.effective_value[ti] = 0

        if sim.t.now('year') >= self.start and len(self.time):
            # Evaluate pattern
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time     = self.time[1:]

            # Apply
            old_val = self.get_target_baseline(sim)
            new_val = (1.0 - self.efficacy)*old_val
            self.set_target_val(sim, new_val)

            # Store results
            self.results.efficacy[ti]        = self.efficacy
            self.results.effective_value[ti] = new_val

        self.ti += 1
        return

    def get_target_baseline(self, sim):
        """
        Retrieve the baseline value the first time, and store it
        for subsequent steps.
        """
        if self.target_baseline is None:
            attr = sim
            for attr_name in self.target_attr_path[:-1]:
                attr = getattr(attr, attr_name)

            final_key = self.target_attr_path[-1]
            self.target_baseline = getattr(attr, final_key)
        return self.target_baseline

    def set_target_val(self, sim, val):
        """
        Actually assign the new value to the final attribute
        """
        attr = sim
        for name in self.target_attr_path[:-1]:
            attr = getattr(attr, name)
        final_key = self.target_attr_path[-1]
        setattr(attr, final_key, val)
        return


class shedding_reduction(WASH):
    """
    A sanitation intervention that modifies the environment's 'shedding_rate'.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','shedding_rate']
        self.get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the 'exposure2env_rate.lam' in the typhoid disease parameters,
    effectively reducing the average number of environmental exposures.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','pars','transmission','exposure2env_rate','lam']
        self.get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Modulates 'rel_trans' in the environment over time via an efficacy pattern.
    Example usage: trapezoid or sinusoidal seasonal patterns.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','rel_trans']
        self.get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        ti  = self.ti
        self.results.efficacy[ti] = 0
        self.results.effective_value[ti] = self.get_target_baseline(sim)

        if sim.t.now('year') >= self.start and len(self.time):
            # Instead of (1 - efficacy)*baseline, we directly set baseline*efficacy
            days = sim.t.now('year') * days_per_year
            self.efficacy = self.efficacy_pattern(days)
            self.time  = self.time[1:]

        new_val = self.efficacy*self.get_target_baseline(sim)
        self.set_target_val(sim, new_val)

        self.results.efficacy[ti]        = self.efficacy
        self.results.effective_value[ti] = new_val

        self.ti += 1
        return


class environmental_cleanup(WASH):
    """
    Modifies the environment's CFU concentration array, e.g. as a result
    of partial or intermittent cleanup.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        # Typically stored in sim.demographics.environmentalpool.sv.cfu_conc
        # but that's an array over time, so we might do partial lookups each step
        self.target_attr_path = ['demographics','environmentalpool','sv','cfu_conc']
        return

    def step(self):
        sim = self.sim
        ti  = self.ti
        if sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # We assume cfu_conc is a timeseries array
            # so we reduce cfu_conc at index=ti-1 by (1- efficacy)
            idx = ti - 1
            if idx < 0:
                idx = 0
            arr_ref = self.get_target_val(sim)
            if idx < len(arr_ref):
                arr_ref[idx] *= (1.0 - efficacy)
                # Record the efficacy in the results
                if 'efficacy' not in self.results:
                    self.results['efficacy'] = np.zeros(sim.t.npts, dtype=float)
                self.results.efficacy[ti] = efficacy

            self.ti += 1
        return

    def get_target_val(self, sim):
        """ Return a reference to the actual array of cfu_conc """
        attr = sim
        for name in self.target_attr_path[:-1]:
            attr = getattr(attr, name)
        final_key = self.target_attr_path[-1]
        return getattr(attr, final_key)


class behavioral_change(WASH):
    """
    Changes each agent's rel_sus by scaling the disease module's rel_sus array
    by (1 - current efficacy).
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','rel_sus']
        return

    def step(self):
        sim = self.sim
        ti  = self.ti
        if sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = self.get_target_baseline(sim)
            new_val = (1.0 - efficacy)*val
            self.set_target_val(sim, new_val)
            if 'efficacy' in self.results:
                self.results.efficacy[ti] = efficacy
        self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Adds an additional CFU load each timestep in the environment,
    according to a user-supplied pattern. E.g. for rainy season surges.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start   = start_year
        self.dur     = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time    = None
        self.ti      = 0
        self.results = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        npts = sim.t.npts
        self.results += ss.Result('seasonal_cfu',
                                  shape=npts,
                                  dtype=float,
                                  timevec=sim.t.timevec,
                                  label="Additional CFU from seasonality")
        return

    def step(self):
        sim = self.sim
        ti  = self.ti
        if sim.t.now('year') >= self.start and len(self.time):
            cfu_add = self.pattern(self.time[0])
            self.time = self.time[1:]

            # Work out the current CFU in the environment
            epool     = sim.demographics['environmentalpool']
            old_val   = epool.sv.cfu_conc[ti-1] * epool.pars.volume
            new_val   = (old_val + cfu_add) / epool.pars.volume
            epool.sv.cfu_conc[ti-1] = new_val

            # Store
            self.results.seasonal_cfu[ti] = cfu_add
            self.ti += 1
        return


##############################################################################
# ------------------ PRODUCTS ------------------------------------------------
##############################################################################
class infectiousness_redux(ss.Product):
    """
    Reduces an agent's infectiousness by a multiplier factor.
    Typically used in acute_treatment.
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
    Clears an agent's infectiousness over time according to a clearance_rate.
    Typically used in infection_clearence.
    """
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction of CFUs per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        dt = sim.t.dt
        # fraction cleared = (clearence_rate/day2year)*dt
        frac_cleared = (self.pars.clearence_rate / day2year) * dt
        cleared      = sim.people.typhoid.infectiousness[uids]*frac_cleared
        sim.people.typhoid.infectiousness[uids] -= cleared
        return


##############################################################################
# ------------------ VACCINATIONS/IMMUNIZATION -------------------------------
##############################################################################
class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention for vaccinating age-eligible people with possible boosters,
    plus a time-varying immunity curve inside the disease module.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.eligibility = self.age_eligibility
        self.coverage_dist = ss.bernoulli(p=0)
        self.vaccinated  = ss.BoolArr('vaccinated')
        self.t_vaccinated= ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated= ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses      = ss.FloatArr('n_doses')
        self.debug        = debug
        if self.debug:
            self.results = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.debug:
            # We store acquired immunity each step for debugging
            shape = (sim.t.npts, sim.pars.n_agents)
            self.results += ss.Result('immunity',
                                      dtype=float,
                                      shape=shape,
                                      label="Acquired Immunity")
        return

    def age_eligibility(self):
        sim = self.sim
        age_min = self.age_pars.get('min_age', 0)
        age_max = self.age_pars.get('max_age', 999)
        return (sim.people.age >= age_min) & (sim.people.age < age_max)

    def step(self):
        sim = self.sim
        ti  = self.ti
        year = sim.t.now('year')

        # Decrement time to booster
        needing_boost = self.t_to_booster > 0
        self.t_to_booster[needing_boost] -= sim.t.dt

        # If within campaign years
        if self.timepoints and ti in self.timepoints:
            # Determine coverage for new dose
            # or acceptance probability for boosters
            idx = sc.findinds(self.timepoints, ti)[0]
            prob = self.prob[idx]
            bprob= self.booster_prob[idx]

            # 1) New first doses
            is_eligible = self.eligibility()
            not_vax     = ~self.vaccinated
            can_first   = is_eligible & not_vax
            self.coverage_dist.set(p=prob)
            accept_first= self.coverage_dist.filter(can_first)
            if len(accept_first):
                self.vaccinated[accept_first]   = True
                self.t_vaccinated[accept_first] = year
                self.a_vaccinated[accept_first] = sim.people.age[accept_first]
                self.n_doses[accept_first]      = 1
                self.t_to_booster[accept_first] = self.dose_interval if self.dose_interval else np.inf

            # 2) Booster
            if bprob>0:
                only_first = (self.n_doses == 1) & (self.t_to_booster <= 0)
                self.coverage_dist.set(p=bprob)
                need_boost = self.coverage_dist.filter(only_first)
                if len(need_boost):
                    self.t_vaccinated[need_boost] = year
                    self.a_vaccinated[need_boost] = sim.people.age[need_boost]
                    self.n_doses[need_boost]     += 1
                    self.t_to_booster[need_boost]= np.inf

        # Update immunity for all vaccinated
        self.update_acquired_immunity()
        # Tweak relative susceptibility
        sim.diseases.typhoid.rel_sus[self.vaccinated.uids] = \
            1.0 - sim.diseases.typhoid.immunity_acquired[self.vaccinated.uids]

        # If debugging, store
        if self.debug:
            self.results.immunity[ti,:] = sim.diseases.typhoid.immunity_acquired[:]

        return

    def update_acquired_immunity(self):
        """ Use the disease's built-in immunity curve for vaccinated people """
        sim = self.sim
        dis = sim.diseases.typhoid

        vax_uids = self.vaccinated.uids
        t0 = self.t_vaccinated[vax_uids]
        a0 = self.a_vaccinated[vax_uids]

        # compute max immunity
        max_imm   = dis.imm_peak(a0)
        fix_imm   = dis.imm_fixed_dur(a0)
        decay     = dis.imm_waning_time(a0)

        # Current time
        now_year  = sim.t.now('year')
        # fraction in box + exponential
        imm_frac  = tyum.box_exponential(now_year, t0, fix_imm, decay)
        dis.immunity_acquired[vax_uids] = np.clip(max_imm*imm_frac, 0, 1)


##############################################################################
# Vaccine products
##############################################################################
class blocking_vaccine(ss.Product):
    """
    A simple product that modifies 'rel_sus' by a factor of (1-efficacy) if leaky,
    or by 0 or 1 if not leaky, i.e. "take" or "no-take".
    """
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # "Take" or not
            rvs = np.random.binomial(1, 1.0 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= rvs
        return


class typhoid_vaccine(ss.Vx):
    """
    A specialized vaccine that modifies probability of infection by
    adjusting rel_sus. If leaky, each person gets partial protection.
    If not leaky, each person is fully protected with probability=efficacy.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            rvs = np.random.binomial(1, (1.0 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= rvs
        return

--------------------------------------------------------------------------------

Notes on Compatibility & Changes:
• Each intervention now defines step(self) instead of apply(self, sim).  
• The code uses self.sim and self.ti instead of referencing sim.ti.  
• Time-based checks (sim.year → sim.t.now('year')) ensure consistency with the library's new time system.  
• Results are now declared with shape=self.sim.t.npts and timevec=self.sim.t.timevec, consistent with the library's updated patterns.  
• Apart from these changes, class names and behavioral logic remain the same as the original.