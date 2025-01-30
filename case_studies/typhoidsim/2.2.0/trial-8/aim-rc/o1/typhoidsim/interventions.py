"""
Refactored Typhoid-based interventions and products for compatibility
with Starsim. They illustrate how to subclass and use ss.Intervention
and ss.Product while referencing a 'typhoid' disease in sim.diseases.typhoid.
Ensure that your simulation defines 'typhoid' states, e.g. in
sim.diseases.typhoid.<...>.

Notes:
• day2year, days_per_year, and any utility functions here are placeholders.
  Adjust or replace them to match your actual code or import them from your 
  local modules.
• If you have a local "Pattern" class or utility math library, adapt the 
  placeholders below accordingly.
• All code assumes the usual Starsim flow, where sim.people.typhoid, 
  sim.diseases.typhoid, etc. are fully initialized states.
"""

import sciris as sc
import numpy as np
import starsim as ss

# ----------------------------------------------------------------------
# Placeholders for any custom or external functionality
# Adjust or replace these with references to your actual code or modules

day2year = 1.0/365.0
days_per_year = 365.0

def box_exponential(t, t0, fixed_dur, decay):
    """
    Placeholder for your box-exponential logic.
    Replaces calls to tyum.box_exponential().
    """
    if t < t0:
        return 0.0
    elapsed = t - t0
    if elapsed < fixed_dur:
        return 1.0
    dec = max(0.0, 1.0 - (elapsed - fixed_dur)/decay)
    return dec

class Pattern:
    """
    Simple placeholder for a time-varying pattern.
    In practice, replace with your local pattern logic if needed.
    """
    def __init__(self, name, pars=None):
        self.name = name
        self.pars = sc.mergedicts(pars)

    def __call__(self, x):
        # Default: just returns a constant if "efficacy" is provided
        # or zero otherwise. Replace or expand to obtain more complex
        # trapezoidal, sinusoidal, or other patterns.
        return self.pars.get('efficacy', 0.0)

# ----------------------------------------------------------------------
# Interventions and Products

__all__ = [
    'base_test',
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning',
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    'behavioral_change',
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


# -- Treatments ----------------------------------------------------------------

class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects. Expects a product (e.g. "infectiousness_redux")
    that reduces or blocks shedding. Only applies while agents remain acute.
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
        self.results += ss.Result(self.name, 'n_treated', sim.t.npts, dtype=int,
                                  label="New or continuing treatments")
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

        # Count how many were treated
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Return the UIDs of acute agents who are eligible to seek or continue treatment.
        You can customize this logic if you want multi-step treatments, etc.
        """
        # If no custom eligibility is specified, default to all acute agents
        if callable(self.eligibility):
            return self.eligibility(sim)
        # Default logic: if agent is in "acute" state and hasn't been treated yet,
        # and "ti_seek_trtmnt" indicates they want to be treated now.
        acute_uids = sim.people.typhoid.acute.true()
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids & seeks_treatment
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears any Typhoid infection in an infected individual (prepatent, acute,
    subclinical, chronic, etc.). Expects a product (e.g. "infectiousness_clearence")
    that progressively reduces shedding until the agent recovers. Agents remain
    under treatment while infected.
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
        self.results += ss.Result(self.name, 'n_treated', sim.t.npts,
                                  dtype=int, label="Treated (total)")
        self.results += ss.Result(self.name, 'n_started_tr', sim.t.npts,
                                  dtype=int, label="Started treatment")
        self.initialized = True
        return

    def step(self):
        sim = self.sim
        new_patients, old_patients = self.get_eligible(sim)

        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        # Administer product
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check for those who had their infectiousness cleared
        treated = new_patients | old_patients
        cleared_uids = treated[sim.people.typhoid.infectiousness[treated] < 0]
        if len(cleared_uids):
            # Reset states to recovered
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for tstate in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[tstate][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            # Re-count states
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Compute UIDs of newly and previously treated infected agents.
        """
        if callable(self.eligibility):
            return self.eligibility(sim)

        infected_uids = sim.people.typhoid.infected.true()
        under_treatment = self.treated.true()
        old_patients = infected_uids & under_treatment
        new_patients = infected_uids & (~under_treatment)
        return new_patients, old_patients


# -- Diagnostics ---------------------------------------------------------------

class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    This intervention tests a fraction prob_t of eligible people each timestep,
    and among tested infected people, returns a positive with probability prob_tp.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None,
                 eligibility_kwargs=None, **kwargs):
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
        self.results += ss.Result(self.name, 'new_positive', sim.t.npts,
                                  dtype=int,   label="New Positive")
        self.results += ss.Result(self.name, 'new_tested', sim.t.npts,
                                  dtype=int,   label="New Tested")
        self.results += ss.Result(self.name, 'positivity', sim.t.npts,
                                  dtype=float, label="Positivity fraction")

        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        self.check_still_positive(sim)

        eligible_uids = self._eligibility(sim)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        infected_uids = sim.people.typhoid.infected.true()
        are_pos_uids = tested_uids & infected_uids
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(
            self.results['new_positive'][sim.ti],
            self.results['new_tested'][sim.ti],
        )
        return

    def check_still_positive(self, sim):
        """
        If a previously positive agent is no longer infected, reset them.
        """
        # Agents who are no longer infected become negative
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def check_eligibility(self, sim):
        """
        Default eligibility function: do not repeatedly test the same person.
        By default, only those who are chronic and who have not been tested yet.
        """
        chronic_uids = sim.people.typhoid.chronic.true()
        # Exclude those who have already been tested
        not_tested = ~self.tested
        return chronic_uids & not_tested

    def _eligibility(self, sim):
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            # If a set or array was provided directly
            return self.eligibility


# -- Environmental interventions -----------------------------------------------
# Basic pattern-based "WASH" classes. Each modifies some parameter or
# array in sim after a start date, with a time-varying efficacy. For
# more complex logic, override apply() or step() calls.

class WASH(ss.Intervention):
    """
    Environmental intervention base class. By default, it looks up a
    'target_baseline' parameter at initialization and modifies it as the sim runs
    (via a pattern or time-varying function).
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy  # pattern for how efficacy changes over time
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # By default, use sim.pars.start, sim.pars.stop, etc.
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - self.start

        # Create the time vector (in years, since default starsim units are years)
        # to index into efficacy over the chosen duration
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)

        self.results += ss.Result(self.name, 'efficacy', sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', sim.t.npts, dtype=float)

        # Convert to a pattern object if it's just a number
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        elif sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        return

    def get_target_baseline(self, sim):
        """
        Helper to retrieve the current baseline for the parameter or attribute
        we want to modify. Subclasses or other logic can override as needed.
        """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return getattr(attr, self.target_attr_path[-1])

    def set_target_value(self, sim, val):
        """
        Set the attribute in sim to val.
        """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def step(self):
        sim = self.sim
        if sim.t.year >= self.start and len(self.time):
            # E.g. compute or read off the next efficacy value
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]  # consume one time point
            new_val = (1.0 - self.efficacy)*self.target_baseline
            self.set_target_value(sim, new_val)

            # Store results
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = new_val
            self.ti += 1
        else:
            # Use baseline if not started yet
            self.results['efficacy'][sim.ti] = 0.0
            self.results['effective_value'][sim.ti] = self.target_baseline
        return


class shedding_reduction(WASH):
    """
    Example of an environmental intervention that modifies
    sim.demographics.environmentalpool.pars.transmission.shedding_rate
    by a time-varying efficacy factor.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'pars',
            'transmission', 'shedding_rate'
        ]
        self.target_baseline = self.get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the # exposures by modifying e.g.
    sim.diseases.typhoid.pars.transmission.exposure2env_rate.lam
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'diseases', 'typhoid', 'pars', 'transmission',
            'exposure2env_rate', 'lam'
        ]
        self.target_baseline = self.get_target_baseline(sim)
        return

    def step(self):
        super().step()
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Example of a custom environmental intervention where we set
    sim.demographics.environmentalpool.pars.transmission.rel_trans
    to efficacy * baseline, with a trapezoidal pattern in the code.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'pars',
            'transmission', 'rel_trans'
        ]
        self.target_baseline = self.get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        if sim.t.year >= self.start and len(self.time):
            day_number = sim.t.year * days_per_year
            # For example, interpret efficacy from a time-based pattern
            self.efficacy = self.efficacy_pattern(day_number)
            new_val = self.efficacy * self.target_baseline
            self.set_target_value(sim, new_val)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = new_val
            self.ti += 1
        else:
            self.results['efficacy'][sim.ti] = 0.0
            self.results['effective_value'][sim.ti] = self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    Example: modifies environmental cfu_conc in a manner consistent with your
    local logic. For instance, you might hold a time series of cfu_conc
    and multiply it by (1 - efficacy).
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        # For example, an array: sim.demographics.environmentalpool.sv.cfu_conc
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'sv', 'cfu_conc'
        ]
        return

    def step(self):
        sim = self.sim
        if sim.t.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # Example: reduce the cfu last index by (1 - efficacy)
            idx = sim.t.ti - 1
            if idx >= 0:
                attr = sim
                for attr_name in self.target_attr_path[:-1]:
                    attr = getattr(attr, attr_name)
                cfu_array = attr  # cfu_array itself
                cfu_array[idx] *= (1.0 - efficacy)

            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Example: modifies sim.diseases.typhoid.rel_sus.
    Usually you’d do agent-based logic, but for demonstration, we reduce
    the global 'rel_sus' parameter as a stand-in.

    Warning: if 'rel_sus' is an array or is per-agent, you'll need more
    logic to loop or filter which agents get changed.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self.get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        if sim.t.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - efficacy)*self.target_baseline
            self.set_target_value(sim, new_val)
            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Sample “seasonality” that adds extra CFUs to the environment each dt.
    Relies on a pattern for how many CFUs to add.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti = 0
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - self.start
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results += ss.Result(self.name, 'seasonal_cfu', len(self.time), dtype=float,
                                  label="Added CFUs from seasonality")
        return

    def step(self):
        sim = self.sim
        if sim.t.year >= self.start and len(self.time):
            cfu_to_add = self.pattern(self.time[0])
            self.time = self.time[1:]
            # Modify environment
            epool = sim.demographics.environmentalpool
            idx = sim.t.ti - 1
            if idx >= 0:
                vol = epool.pars.volume
                cfu_conc_arr = epool.sv.cfu_conc
                old_val = cfu_conc_arr[idx] * vol
                cfu_conc_arr[idx] = (old_val + cfu_to_add) / vol
            self.results['seasonal_cfu'][self.ti] = cfu_to_add
            self.ti += 1
        return


# -- Products ------------------------------------------------------------------

class infectiousness_redux(ss.Product):
    """
    A product that multiplies an agent’s acute infectiousness by a
    user-supplied factor.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    A product that progressively reduces an agent’s infectiousness until
    fully cleared (and then toggles them to recovered).
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(clearence_rate=0.2)  # fraction per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        # estimate how many CFUs are cleared in one time step
        # converting daily rate into “per step if dt !=1”
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.pars.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


# -- Example: Vaccination with multi-step logic -------------------------------

class vaccination_with_waning(ss.RoutineDelivery):
    """
    Demonstration: vaccinate a population within certain age bounds, with a booster
    dose after some interval. The “waning” is implemented by combining local
    logic in update_acquired_immunity() with “typhoid.immunity_acquired”.
    Adjust as needed for your codebase.
    """
    def __init__(self, *args, booster_prob=0.0, dose_interval=None,
                 label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = sc.objdict(age_pars)
        self.debug = debug

        self.coverage_dist = ss.bernoulli(p=0.0)
        self.eligibility = None

        self.vaccinated   = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses      = ss.FloatArr('n_doses')
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # If you want timeseries for the entire population’s immunity, you can store them
        if self.debug:
            self.results += ss.Result(self.name, 'immunity',
                                      shape=(sim.t.npts, sim.pars.n_agents),
                                      dtype=float, label="Acquired Immu. Time series")
        return

    def check_eligibility_age(self, sim):
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        is_in_age = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_in_age.uids

    def update_acquired_immunity(self, sim, uids):
        """
        Basic example: read each agent's vaccination time,
        compute a peak and a box_exponential decay, combine with any existing immunity.
        """
        # retrieve disease module
        typhoid = sim.diseases.typhoid

        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]

        # Example formula or placeholders
        # E.g. max immunity depends on age, and stays fixed for "fixed_dur" years
        # then decays linearly for "decay" more years
        max_immunity = typhoid.imm_peak(a_vax)       # custom function
        fixed_immunity = typhoid.imm_fixed_dur(a_vax)
        decay = typhoid.imm_waning_time(a_vax)

        year_now = sim.t.year
        for i, uid in enumerate(uids):
            # each agent's box_exponential
            tvax_i = t_vax[i]
            # Build the fraction “progress to peak”:
            frac = box_exponential(year_now, tvax_i, fixed_immunity[i], decay[i])
            typhoid.immunity_acquired[uid] = np.clip(max_immunity[i]*frac, 0, 1.0)
        return

    def step(self):
        sim = self.sim
        # base routine logic from ss.RoutineDelivery
        if sim.t.year >= self.start_year and sim.t.year <= self.end_year:
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            p_annual = self.prob[ti]
            booster_p_annual = self.booster_prob[ti]
            self.coverage_dist.set(p=p_annual)

            # Agents within age range who have not been vaccinated
            is_in_age = self.check_eligibility_age(sim)
            not_vaccinated = ~self.vaccinated
            new_candidates = is_in_age & not_vaccinated
            new_accept = self.coverage_dist.filter(new_candidates)

            if len(new_accept):
                self.vaccinated[new_accept] = True
                self.t_vaccinated[new_accept] = sim.t.year
                self.a_vaccinated[new_accept] = sim.people.age[new_accept]
                self.n_doses[new_accept] = 1
                self.t_to_booster[new_accept] = self.dose_interval

            # handle boosters
            if booster_p_annual > 0:
                self.coverage_dist.set(p=booster_p_annual)
                # decrement t_to_booster for all who have dose #1
                needs_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0)
                # if coverage_dist passes, apply booster
                new_boosters = self.coverage_dist.filter(needs_booster)
                if len(new_boosters):
                    self.n_doses[new_boosters] += 1
                    self.t_to_booster[new_boosters] = np.inf
                    self.t_vaccinated[new_boosters] = sim.t.year
                    self.a_vaccinated[new_boosters] = sim.people.age[new_boosters]

            # update t_to_booster
            active_1dose = (self.n_doses == 1) & (self.t_to_booster > 0)
            self.t_to_booster[active_1dose] -= sim.t.dt

        # For everyone vaccinated, apply the immunity logic
        vaccinated = self.vaccinated.true()
        if len(vaccinated):
            self.update_acquired_immunity(sim, vaccinated)
            # Example: “rel_sus = 1 - immunity”
            sim.diseases.typhoid.rel_sus[vaccinated] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated]

        # debugging
        if self.debug and len(vaccinated):
            self.results['immunity'][sim.ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return


class blocking_vaccine(ss.Product):
    """
    Simple product that reduces probability of infection by setting
    typhoid.susceptibility or .rel_sus for each agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # “All or nothing” – with probability “efficacy”, agent is fully protected
            # i.e. rel_sus=0; else unchanged
            block = np.random.binomial(1, self.pars.efficacy, size=len(uids))
            # block=1 => set rel_sus=0
            # block=0 => unchanged
            current_sus = people.typhoid.rel_sus[uids]
            new_sus = current_sus*(1 - block)  # 0 if block=1
            people.typhoid.rel_sus[uids] = new_sus
        return


class typhoid_vaccine(ss.Product):
    """
    Another variant that modifies rel_sus. If leaky=True, it scales down rel_sus
    by an effectiveness factor. If leaky=False, it uses “all or nothing”.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            mask = np.random.binomial(1, 1 - self.pars.efficacy, size=len(uids))
            # mask=1 => no coverage => keep old sus
            # mask=0 => coverage => rel_sus=0
            oldvals = people.typhoid.rel_sus[uids]
            newvals = oldvals*mask
            people.typhoid.rel_sus[uids] = newvals
        return