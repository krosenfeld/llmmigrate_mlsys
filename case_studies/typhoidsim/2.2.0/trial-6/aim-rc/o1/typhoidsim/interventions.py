"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
Maintains the same style, functionality, and structure as the original code,
adapted for the Starsim library.
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = [
    # Diagnostics
    'base_test',
    # Treatments
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning',
    # Environmental
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    # Behavioral
    'behavioral_change',
    # Products
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]

# -----------------------------------------------------------------------------
# Below are small stubs to replicate any external functionality referred to in
# the original code's relative imports.
# -----------------------------------------------------------------------------

day2year = 1.0/365.0
days_per_year = 365.0

class Pattern:
    """
    A simple pattern class to represent a time-dependent function or schedule
    for the intervention efficacy. You can replace this dummy version with any
    advanced logic needed.
    """
    def __init__(self, name, pars=None):
        self.name = name
        self.pars = sc.mergedicts(pars)

    def __call__(self, x):
        """
        Return the pattern value at time x. This dummy version just returns a
        constant 'efficacy' if supplied, or 1.0 if not.
        """
        return self.pars.get('efficacy', 1.0)

def box_exponential(current_time, start_time, fixed_immunity, decay):
    """
    A stub for the logic to compute an exponentially decaying factor once the
    time surpasses (start_time + fixed_immunity). Before that time, returns 1.0.
    After that time, returns an exponential decay.

    current_time : the current time, in years
    start_time   : the time at which immunity or effect began
    fixed_immunity : the time in years for which no decay happens
    decay        : the timescale for exponential decay
    """
    dt = current_time - (start_time + fixed_immunity)
    if dt <= 0:
        return 1.0
    else:
        return float(np.exp(-dt / decay))


# -----------------------------------------------------------------------------
# Interventions
# -----------------------------------------------------------------------------

class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects. Usually used for Typhoid.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction in shedding by reducing the individual's
    infectiousness level.

    Basic mechanics:
      1. Find candidate agents:
         - new: acute agents who are untreated and would seek treatment today
      2. Among new candidates, decide who actually receives treatment
      3. Administer product to them
      4. Track how many were treated today
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        # Track who is treated
        self.treated = ss.BoolArr('treated')

        # Store results
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated', shape=sim.t.npts, dtype=int)
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Return the UIDs of new candidates for treatment. By default, looks for:
          - those who are acute
          - those who have a 'ti_seek_trtmnt' matching the current time index
        """
        if self.eligibility is not None:
            return self.eligibility(sim)

        # Default logic
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic).

    This is expected to use the "infectiousness_clearence" product, which
    reduces the individual's infectiousness each timestep. Once it falls below 0,
    we assume fully cleared and reset disease states accordingly.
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
        self.results += ss.Result(self.name, 'n_treated',      shape=sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'n_started_tr',   shape=sim.t.npts, dtype=int)
        return

    def apply(self, sim):
        new_patients, old_patients = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if newly_treated:
            self.product.administer(sim, new_patients)  # CRN safe
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(sim, old_patients)

        # Result bookkeeping
        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti]    = all_treated

        # Check if the individuals were cleared in this timestep
        self._check_for_clearance(sim, new_patients, old_patients)
        return

    def get_eligible(self, sim):
        """Find new infected (untreated) plus old infected (still under treatment)."""
        if self.eligibility is not None:
            return self.eligibility(sim)

        infected_uids = (sim.people.typhoid.infected).uids
        under_treatment = (self.treated).uids
        untreated = infected_uids.remove(under_treatment)  # All infected not under treatment
        return untreated, infected_uids.intersect(under_treatment)

    def _check_for_clearance(self, sim, new_patients, old_patients):
        """Check if any of the treated have infectiousness<0 => disease cleared."""
        treated = new_patients | old_patients
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset disease states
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

            # Now mark them recovered
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            # Recount results for the disease
            sim.people.typhoid.update_results()
        return


class base_test(ss.Intervention):
    """
    Default diagnostic test for Chronic Typhoid carriers.

    Basic logic:
      1. Probability of testing an eligible person (prob_t).
      2. Probability of a tested infected person testing positive (prob_tp).
      3. Mark tested & positive states for results.
      4. By default, only tests chronic carriers who haven't been tested yet.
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
        self.results += ss.Result(self.name, 'new_positive', shape=sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'new_tested',   shape=sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'positivity',   shape=sim.t.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def apply(self, sim):
        # If test positives from prior steps are no longer infected, reset them
        self.check_still_positive(sim)

        # Determine who is eligible and who is tested
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        tested_count = len(tested_uids)

        # Among tested, see who is infected
        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = tested_uids.intersect(infected_uids)

        # Of those infected, see who actually tests positive
        self.test_dist.set(p=self.prob_tp)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        pos_count = len(tested_pos_uids)

        # Mark states
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        # Update results
        self.results['new_tested'][sim.ti]   = tested_count
        self.results['new_positive'][sim.ti] = pos_count
        self.results['positivity'][sim.ti]   = sc.safedivide(pos_count, tested_count)

        return tested_uids

    def check_still_positive(self, sim):
        """If someone who was previously positive is no longer infected, set them to not positive."""
        no_longer_infected = (~sim.people.typhoid.infected).uids
        self.positive[no_longer_infected] = False
        return

    def check_eligibility(self, sim):
        """Default: test chronic carriers who haven't been tested."""
        return (sim.people.typhoid.chronic & ~self.tested).uids

    def _eligibility(self, sim):
        """If user-supplied eligibility is a function, call it; otherwise treat as UIDs."""
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        return self.eligibility


# -----------------------------------------------------------------------------
# Environmental Interventions
# -----------------------------------------------------------------------------

class WASH(ss.Intervention):
    """
    Base class for an environmental or behavioral intervention that modulates
    a specified attribute in the model (e.g. a shedding rate) over time
    according to an 'efficacy pattern'. Typically, the user provides either a
    constant efficacy or a Pattern object for time dependence.

    Subclasses must define self.target_attr_path as a list of attributes that
    can be read and written, e.g. ['demographics','environmentalpool','pars',
    'transmission','shedding_rate'].

    The WASH class handles:
      - storing the original baseline of that attribute
      - updating it each timestep according to the pattern
      - result tracking (efficacy, effective value of the target)
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy if isinstance(efficacy, Pattern) else None
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None

        # If user supplied a number, treat it as a constant pattern
        if sc.isnumber(efficacy):
            self.efficacy_pattern = Pattern('efficacy', dict(efficacy=efficacy))
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        self.results += ss.Result(self.name, 'efficacy',        shape=sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', shape=sim.t.npts, dtype=float)
        return

    def _get_target_baseline(self, sim):
        """Retrieve the baseline value for the path specified in target_attr_path."""
        obj = sim
        for attr_name in self.target_attr_path[:-1]:
            obj = getattr(obj, attr_name)
        return getattr(obj, self.target_attr_path[-1])

    def _set_target_value(self, sim, val):
        """Set the attribute in the path to val."""
        obj = sim
        for attr_name in self.target_attr_path[:-1]:
            obj = getattr(obj, attr_name)
        setattr(obj, self.target_attr_path[-1], val)
        return

    def apply(self, sim):
        """
        If we are within the time interval of the intervention, compute the next
        efficacy from the pattern for this step, and update the target attribute.
        """
        # By default, do nothing if not yet started or finished
        if sim.year < self.start or not len(self.time):
            if self.target_baseline is not None:
                # Keep it set to the baseline
                self.results['effective_value'][sim.ti] = self.target_baseline
            return

        # Pop from the front of the time array
        tau = self.time[0]
        self.time = self.time[1:]

        # Evaluate the pattern
        self.efficacy = self.efficacy_pattern(tau) if self.efficacy_pattern is not None else 0.0
        newval = (1.0 - self.efficacy) * self.target_baseline
        self._set_target_value(sim, newval)
        self._update_results(sim, newval)
        self.ti += 1
        return

    def _update_results(self, sim, newval):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = newval
        return


class shedding_reduction(WASH):
    """
    Example: simulates sanitation interventions (e.g. latrines, sewage disposal).
    The target is something like "transmission.shedding_rate".
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Example: reduces the frequency of exposure events to the environment
    (e.g. avoiding street food, water sources).
    The target might be "exposure2env_rate.lam".
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','pars','transmission','exposure2env_rate','lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Example: a more specialized environment intervention that modifies
    'rel_trans' in the environment with possibly a trapezoidal or other pattern
    that can't be handled purely by the base WASH logic.
    """

    def init_pre(self, sim):
        super(ss.Intervention, self).init_pre(sim)  # skip WASH init, do minimal
        # Then handle own logic
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'efficacy', shape=sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', shape=sim.t.npts, dtype=float)

        # Set path
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','rel_trans']
        # Grab baseline
        obj = sim
        for attr_name in self.target_attr_path[:-1]:
            obj = getattr(obj, attr_name)
        self.target_baseline = getattr(obj, self.target_attr_path[-1])
        self.ti = 0
        return

    def apply(self, sim):
        if sim.year < self.start or not len(self.time):
            self.results['effective_value'][sim.ti] = self.target_baseline
            return
        # Evaluate pattern
        time_days = sim.year * days_per_year
        self.efficacy = self.efficacy_pattern(time_days) if self.efficacy_pattern else 1.0

        # Write
        obj = sim
        for attr_name in self.target_attr_path[:-1]:
            obj = getattr(obj, attr_name)
        setattr(obj, self.target_attr_path[-1], self.efficacy * self.target_baseline)

        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = self.efficacy * self.target_baseline
        self.ti += 1
        return


class environmental_cleanup(WASH):
    """
    Example: reduces the CFU in the environment (like cleaning or bleaching).
    The target might be an array or timeseries of CFUs, so we handle it differently.
    """

    def init_pre(self, sim):
        # Note we do want WASH init here
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','sv','cfu_conc']
        return

    def apply(self, sim):
        # Instead of a single scalar, we might treat each time index as an array.
        if sim.year >= self.start and len(self.time):
            eff = self.efficacy_pattern(self.time[0]) if self.efficacy_pattern else 0.0
            self.time = self.time[1:]
            # Retrieve prior CFU, reduce by eff
            # "cfu_conc" is presumably an array that depends on time index
            # For example, cfu_conc[sim.ti-1] might be the CFU at t-1
            # Must fetch it, reduce, set it
            obj = sim
            for attr_name in self.target_attr_path[:-1]:
                obj = getattr(obj, attr_name)

            cfu_conc_array = getattr(obj, self.target_attr_path[-1])
            if sim.ti > 0 and sim.ti-1 < len(cfu_conc_array):
                old_val = cfu_conc_array[sim.ti-1]
                new_val = (1.0 - eff) * old_val
                cfu_conc_array[sim.ti-1] = new_val
                self.results['efficacy'][self.ti] = eff
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Example: a personal/behavioral intervention that reduces an individual's
    relative susceptibility or transmissibility, e.g. consistent handwashing.
    The target might be diseases.typhoid.rel_sus or .rel_trans, etc.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            eff = self.efficacy_pattern(self.time[0]) if self.efficacy_pattern else 0.0
            self.time = self.time[1:]
            new_val = (1.0 - eff) * self.target_baseline
            self._set_target_value(sim, new_val)
            self.results['efficacy'][self.ti] = eff
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Adds CFUs to the environment on top of what is already present, e.g. due to
    rainy season surges, flooding, or other seasonal factors.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern if isinstance(seasonal_pattern, Pattern) else None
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
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'seasonal_cfu', shape=len(self.time), dtype=float)
        return

    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            cfu_to_add = self.pattern(self.time[0]) if self.pattern else 0.0
            self.time = self.time[1:]
            # Get the environment
            envpool = sim.demographics['environmentalpool']
            # Example logic: add CFUs to concentration
            if sim.ti > 0 and sim.ti-1 < len(envpool.sv.cfu_conc):
                old_val = envpool.sv.cfu_conc[sim.ti-1] * envpool.pars.volume
                envpool.sv.cfu_conc[sim.ti-1] = (old_val + cfu_to_add) / envpool.pars.volume
                self.results['seasonal_cfu'][self.ti] = cfu_to_add
            self.ti += 1
        return


# -----------------------------------------------------------------------------
# Products
# -----------------------------------------------------------------------------

class infectiousness_redux(ss.Product):
    """
    Simple product that reduces the agent's infectiousness by some multiplier
    each time it is administered. Typically used for acute or symptomatic phases.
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
    Product that clears infectiousness over time, by subtracting a fraction each
    time (like a continuous antibiotic). If the result goes below 0, we interpret
    it as fully cleared.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def administer(self, sim, uids):
        # This is effectively a constant fraction "clearence_rate" per day
        # in a dt-based simulation. Compute how much to subtract from infectiousness
        cfrac = (self.pars.clearence_rate / day2year) * sim.t.dt
        delta = sim.people.typhoid.infectiousness[uids] * cfrac
        sim.people.typhoid.infectiousness[uids] -= delta
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    Example of vaccination that sets immunity in an individual's immune system,
    which then wanes over time. This approach updates an 'acquired immunity'
    variable in the disease that modifies the individual's infection probability.

    Typically, logic for:
      - first dose
      - booster dose with some probability
      - track dosing times
      - reduce susceptibility (rel_sus = 1 - imm_acquired)
      - immunity decays based on a function
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.debug = debug

        # track coverage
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
        # Convert booster prob to same shape as main prob
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))
        if self.debug:
            self.results += ss.Result(self.name, 'immunity', shape=(sim.t.npts, sim.pars.n_agents), dtype=float)
        return

    def age_eligibility(self, sim):
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', np.inf)
        return (sim.people.age >= min_age) & (sim.people.age < max_age)

    def update_acquired_immunity(self, sim, uids):
        """
        Compute the updated immunity for each UID based on time since vaccination.
        Logic references a hypothetical "imm_peak", "imm_fixed_dur", "imm_waning_time"
        from the disease module, then uses box_exponential for final.
        """
        typh = sim.diseases.typhoid
        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]

        max_immunity   = typh.imm_peak(a_vax)
        fixed_immunity = typh.imm_fixed_dur(a_vax)
        decay          = typh.imm_waning_time(a_vax)

        # The call below could be vectorized properly
        year = sim.year
        new_imm = np.zeros(len(uids), dtype=float)
        for i,uid in enumerate(uids):
            new_imm[i] = max_immunity[i] * box_exponential(year, t_vax[i], fixed_immunity[i], decay[i])
        typh.immunity_acquired[uids] = np.clip(new_imm, 0.0, 1.0)
        return

    def apply(self, sim):
        """
        Each timestep, check coverage for new vaccines and booster logic.
        Then compute updated acquired immunity and set rel_sus accordingly.
        """
        # Check if in range
        if not (self.start_point <= sim.ti <= self.end_point):
            return

        self.t_to_booster[self.t_to_booster > 0.0] -= sim.t.dt
        ti = sc.findinds(self.timepoints, sim.ti)[0]
        prob = self.prob[ti]
        booster_prob = self.booster_prob[ti]

        # People eligible by age
        is_eligible = self.age_eligibility(sim)
        never_vaccinated = is_eligible & (~self.vaccinated)
        self.coverage_dist.set(p=prob)
        new_accept = self.coverage_dist.filter(never_vaccinated)

        # If new acceptors, set times
        if len(new_accept):
            self.vaccinated[new_accept]   = True
            self.t_vaccinated[new_accept] = sim.year
            self.a_vaccinated[new_accept] = sim.people.age[new_accept]
            self.n_doses[new_accept]      = 1
            self.t_to_booster[new_accept] = self.dose_interval

        # For boosters
        if booster_prob > 0.0:
            booster_eligible = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
            self.coverage_dist.set(p=booster_prob)
            new_boosters = self.coverage_dist.filter(booster_eligible)
            if len(new_boosters):
                self.t_vaccinated[new_boosters] = sim.year
                self.a_vaccinated[new_boosters] = sim.people.age[new_boosters]
                self.n_doses[new_boosters]     += 1
                self.t_to_booster[new_boosters] = np.inf

        # Update immunity for all vaccinated
        vax_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vax_uids)
        sim.diseases.typhoid.rel_sus[vax_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vax_uids]

        if self.debug:
            self.results["immunity"][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return vax_uids


class blocking_vaccine(ss.Product):
    """
    Simple blocking vaccine that modifies the agent's susceptibility
    whenever administered. If 'leaky=True', it reduces by efficacy fraction
    each time; if 'leaky=False', there's a probability of 100% protection or 0%.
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
            # Probability "efficacy" that vaccine is fully protective
            # => multiply rel_sus by either 0 or 1 accordingly
            picks = np.random.binomial(n=1, p=1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] = people.typhoid.rel_sus[uids] * picks
        return


class typhoid_vaccine(ss.Vx):
    """
    A (conceptual) Typhoid vaccine as a SS Product, with a user-specified efficacy.
    If leaky=False, each vaccinated agent is fully protected with probability=efficacy
    at time of administration.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        If leaky, multiply rel_sus by (1 - efficacy).
        Otherwise, stochastically set (1-efficacy) fraction unprotected,
        the rest fully protected => multiply rel_sus by 0 for those.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            picks = np.random.binomial(n=1, p=1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] = people.typhoid.rel_sus[uids] * picks
        return