"""Define "passive" observation methods (monitors) that do not interfere with the
course of a disease or with a simulation.

These classes are derived from starsim's Analyzer so they can be executed in a
specific part of the simulation workflow.

--------------------------------------------------------------------------------
NOTES:
- References to "typhoidsim" have been replaced with local helper functions and
  placeholders, to ensure compatibility with starsim's structure.
- If you had additional code in typhoidsim.defaults or typhoidsim.utils, those
  functionalities should be integrated here, or you can adapt these placeholder
  functions to your local codebase.
--------------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


# -------------------------------------------------------------------------------
# Helper placeholders to mimic former "typhoidsim.defaults" and "typhoidsim.utils"
# -------------------------------------------------------------------------------

sorry_msg = "This feature is not yet implemented. Please implement or override appropriately."

def generate_age_bin_labels(age_bins):
    """
    Helper function to generate human-readable labels for each consecutive pair
    in a list/array of age bins.
    """
    labels = []
    for i in range(len(age_bins) - 1):
        labels.append(f"{age_bins[i]}-{age_bins[i+1]}")
    return labels

def get_attr_vals(sim, path, attrname):
    """
    Helper that retrieves attribute values from a sim object based on a 'path'
    specification. The path is typically a tuple describing how to navigate
    within the sim to find the attribute.
    
    Example:
        If path == ("people", ), then we retrieve from sim.people.<attrname>;
        If path == ("diseases", "typhoid"), then we retrieve from sim.diseases["typhoid"].<attrname>;
        Otherwise, adapt as needed for your simulation's data structures.
    """
    if not isinstance(path, (tuple, list)):
        raise ValueError(f"Path must be a tuple or list, got: {path}")

    # Start from sim
    current = sim
    if path:
        # For the first level, handle "people", "diseases", or direct attribute
        first = path[0]
        if first == 'people':
            current = sim.people
            subpath = path[1:]
        elif first == 'diseases':
            # e.g. path might be ("diseases", "typhoid")
            if len(path) < 2:
                raise ValueError(f"Path {path} too short to specify a disease name.")
            disease_name = path[1]
            current = sim.diseases[disease_name]
            subpath = path[2:]
        else:
            # e.g. path might be ("module_name",) or something else
            current = getattr(sim, first, None)
            subpath = path[1:]
        # Traverse further levels (if any)
        for p in subpath:
            current = getattr(current, p)
    # Finally, retrieve the actual attribute
    return getattr(current, attrname)


# -------------------------------------------------------------------------------
# Base Monitor
# -------------------------------------------------------------------------------
class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes, i.e. "monitors."
    These do not alter the simulation state but track or record data for analysis.
    """

    def __init__(self, period=None, **kwargs):
        """
        Args:
            period (float or None): The observation period for this monitor.
                                    Unused by default, can be used by derived classes.
        """
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(sorry_msg)

    def to_df(self):
        raise NotImplementedError(sorry_msg)


# -------------------------------------------------------------------------------
# histograms_by_age_sex_monitor
# -------------------------------------------------------------------------------
class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep and stores them
    as starsim Results. A typical use case is to track incidence or prevalence
    in discrete age and sex bins over time.

    'scaling' is a factor used to scale recorded counts. For instance, if in your
    real-world observations only a fraction of cases are captured (due to under-
    reporting or test sensitivity), you can set scaling < 1.0 to reflect that.
    By default scaling=1.0 (i.e. record all).

    By default, no time aggregation is performed (each valid timestep is recorded).
    Optionally, you can aggregate across multiple steps if aggregate_time is one
    of {"mean","min","max","median","sum"}, or store a single (or partial) time
    point if "subsample".

    Example usage:
        mon = histograms_by_age_sex_monitor(
            age_bins=[0,5,10,20,30,50,70,120],
            record_from=2020,
            record_until=2030,
            aggregate_sex=False,
            aggregate_time=None,
            scaling=0.5,
        )
        sim = ss.Sim(..., analyzers=mon).run()
        mon.plot()
        df = mon.to_df()
    """

    def __init__(
        self,
        age_bins=None,
        age_bin_labels=None,
        to_record=None,
        record_from=None,
        record_until=None,
        aggregate_sex=False,
        aggregate_time=None,
        scaling=1.0,
        resampling_period=None,
        name=None,
    ):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.array([0, 120])
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0  # Index for how many timepoints have been recorded

        # Internally computed
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None

        # StarSim Results
        self.stocks = ss.Results(self.name)  # "Stock" data used for intermediate accumulation
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Decide how to aggregate over time
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in set(aggregation_functions):
            self.monitor_step = round(self.resampling_period / sim.pars.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.pars.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            # No time aggregation, record at each step
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt

        # Create output yearvec
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide how many timepoints to store in final results vs. internal
        if (self.aggregate_time is None) or (self.aggregate_time == "subsample"):
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # The 'stock_ntpts' is how many timesteps are stored in raw form before we aggregate
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = 0.5*(self.age_bins[:-1] + self.age_bins[1:])

        # If user did not specify the states/attributes to record, define defaults
        if self.to_record is None:
            # Example states
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            self.to_record = {st: {"path": ("diseases", "typhoid")} for st in states_of_interest}
            # Also record 'alive' from the People object
            self.to_record["alive"] = {"path": ("people", )}

        # Create the actual results objects
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record '{attrname}' because 'path' is missing. "
                    "Please supply e.g. {'path': ('diseases','typhoid')}."
                )

            # Choose label for the result
            if attrname.startswith("ti_"):
                # "ti_infected" => "n_infected" or "new_infected"
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            # If "label" is provided, use it; else default
            user_label = specs.get("label", None)
            reslbl = user_label if user_label else attrlbl

            self.attrname_to_stockname[attrname] = attrlbl

            # For sex
            if self.aggregate_sex:
                sexes = ["b"]  # aggregate both sexes
            else:
                sexes = ["f", "m"]

            # Create intermediate "stock" arrays, shape=(stock_ntpts, agebins)
            for sx in sexes:
                self.stocks += [
                    ss.Result(
                        name=self.name,
                        label=f"{sx}_{reslbl}",
                        shape=(self.stock_ntpts, self.nags),
                        scale=False
                    )
                ]
                # Create the final data container
                self.results += [
                    ss.Result(
                        name=self.name,
                        label=f"{sx}_{reslbl}",
                        shape=(self.ntpts, self.nags),
                        scale=True
                    )
                ]

        # Also store a "yearvec" result
        self.results += [
            ss.Result(
                name=self.name,
                label="yearvec",
                shape=(self.ntpts,),
                scale=False
            )
        ]

        # Configure for individual or aggregated sexes
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        # If we want to treat female and male separately vs aggregated
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Determine the bounds [record_from, record_until] of observation, clamped
        to [sim.pars.start, sim.pars.stop], if not otherwise specified.
        """
        start_year = sim.pars.start
        stop_year = sim.pars.stop

        if self.record_from is not None:
            start_year = max(start_year, self.record_from)
        if self.record_until is not None:
            stop_year = min(stop_year, self.record_until)

        self.record_from = start_year
        self.record_until = stop_year
        return

    # ---------------------------------------------------------------------------
    # Internally used methods for writing data to the "stocks" array
    # ---------------------------------------------------------------------------
    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        If sexes are separated, record female counts and male counts in separate arrays.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals

    def _record_b(self, b_vals, stock_name):
        """
        If sexes are aggregated, record total across sexes in a single array
        (label: "b_").
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals

    # ---------------------------------------------------------------------------
    # Methods for applying the recording on each step
    # ---------------------------------------------------------------------------
    def _apply_individual_sexes(self, sim):
        """
        Count how many of each attribute appear in each bin, separated by sex.
        For "ti_XXXX" states, interpret them as "new" events if the attribute
        value is exactly the current time index (ti).
        """
        ti = sim.ti
        living = sim.people.alive
        living_males = sim.people.male & living
        living_females = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = get_attr_vals(sim, path, attrname)

            if attrname.startswith("ti_"):
                # New events if eq to current ti
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stname)

    def _apply_aggregated_sexes(self, sim):
        """
        Count how many of each attribute appear in each bin, aggregated across sexes.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = get_attr_vals(sim, path, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living).uids
            else:
                b_uids = (vals & living).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stname)

    # ---------------------------------------------------------------------------
    # Methods controlling sampling frequency
    # ---------------------------------------------------------------------------
    def _default_sampling(self, sim):
        # If user says "subsample", we only record if (sim.ti % monitor_step == 0)
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1

    def _aggregate_sampling(self, sim):
        # If user is aggregating over time (continuous), we store each step,
        # to be aggregated after the sim finishes
        self._apply(sim)
        self.ti += 1

    def apply(self, sim):
        """
        Called at each timestep - if sim.year is within [record_from, record_until],
        then record data (depending on aggregator settings).
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)

    def aggregate(self, vals):
        """
        If an aggregator is set, e.g. "mean", we slice the 'vals' array in
        blocks of self.monitor_step, apply the aggregator, and produce a shorter
        result array.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        # shape: (self.stock_ntpts, nags) => block shape => (nblocks, monitor_step, nags)
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(
            -1, self.monitor_step, self.nags
        )
        if remainder != 0:
            main_down = self.agg_func(reshaped_data, axis=1)
            if main_down.shape[0] == self.ntpts:
                return main_down
            remainder_block = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([main_down, remainder_block[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def finalize_results(self):
        """
        At end of sim, if an aggregator is set, apply it to go from "stocks"
        to the final results array. Otherwise, copy stocks directly to results.
        """
        for stname in self.stocks:
            if self.agg_func is not None:
                self.results[stname][:] = self.aggregate(self.stocks[stname][:])
            else:
                self.results[stname][:] = self.stocks[stname][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    # ---------------------------------------------------------------------------
    # Conversions / Plotting
    # ---------------------------------------------------------------------------
    def to_df(self):
        """
        Transform results to a single pandas DataFrame, i.e. long-form data with
        columns [label, x, age_bin_lb, age_bin_ub, age_bin_label, year].
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                # The yearvec is used as the "time" dimension
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec,
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot each histogram as a bar chart for selected timepoints. If t_index is
        None, pick a few random timepoints.

        Args:
            key (str): If specified, only plot results whose label starts with "key".
            t_index (list/int): Indices into the yearvec array to be plotted.
            fig (Figure): If provided, plot into this figure.
            style (str): Plotting style to use (default: "fancy").
            fig_kw (dict): passed to plt.subplots()
            plot_kw (dict): passed to plt.bar()
        """
        # Flatten results but remove yearvec
        flat = self.results.flatten()
        if 'yearvec' in flat:
            flat.pop('yearvec')

        # Setup
        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'alpha': 0.2}, plot_kw)

        yearvec = self.yearvec
        if t_index is None:
            if len(yearvec) > 2:
                # pick up to 5 random time points
                sel = min(len(yearvec), 5)
                t_index = np.random.choice(np.arange(len(yearvec)), sel, replace=False)
            else:
                t_index = [0]  # fallback if there's only 1 point

        # Filter by key if desired
        if key is not None:
            new_flat = {}
            for k, v in flat.items():
                if k.startswith(key):
                    new_flat[k] = v
            flat = new_flat

        # Create figure if needed
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (thiskey, res) in zip(axs, flat.items()):
                # Plot bar for each time index
                for tidx in sorted(t_index):
                    ax.bar(
                        x=np.arange(self.nags),
                        height=res[tidx],
                        label=f"t={yearvec[tidx]:.2f}",
                        **plot_kw
                    )
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_xlabel("Age group")
                ax.set_title(getattr(res, "label", thiskey))
                ax.legend()

            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a 'waterfall'-style or 'stacked' chart of how the distribution changes
        over time. Each row on the plot corresponds to a time slice, with a bar or
        shape representing distribution across age groups.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        if 'yearvec' in flat:
            flat.pop('yearvec')

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3)/6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        # Decide how many timepoints to show
        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw.pop('y_scaling', 0.9)

        if key is not None:
            new_flat = {}
            for k, v in flat.items():
                if k.startswith(key):
                    new_flat[k] = v
            flat = new_flat

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (thiskey, res) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    data_ti = res[ti, :]
                    if data_ti.sum() < 1e-12:
                        # Edge case: no data at this time
                        continue
                    # Probabilities or normalized
                    normed = data_ti / data_ti.sum()
                    # Sample from distribution to approximate a kernel
                    try:
                        samples = np.random.choice(
                            self.age_bin_centers,
                            size=self.nags * 200,
                            p=normed
                        )
                        # Estimate distribution
                        kde = gaussian_kde(samples)
                        xd = self.age_bin_centers
                        yd = kde(xd)
                        yd = yd / yd.max() + y_scaling * idx
                        # Plot "filled" area
                        ax.fill_between(xd, y_scaling * idx, yd, color='#2f72de', alpha=0.3)
                        ax.bar(
                            xd, normed,
                            bottom=y_scaling * idx,
                            color='#2f72de',
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(xd, yd, color='black', alpha=0.7)
                    except:
                        # In case of degenerate distribution or other numerical issues
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[t]}" for t in t_indices])
                ax.set_ylabel('Year')
                ax.set_title(getattr(res, 'label', thiskey))
            sc.figlayout(fig=fig)
        return fig


# -------------------------------------------------------------------------------
# states_consistency_monitor
# -------------------------------------------------------------------------------
class states_consistency_monitor(Monitor):
    """
    Simple debug monitor that checks for mutually exclusive or collectively
    exhaustive states each timestep. If a check fails, it raises an error.
    Typically used to ensure certain logical constraints remain valid throughout
    a simulation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Example checks for 'typhoid' states. Adjust to your disease model's
        states if needed.
        """
        try:
            typ = sim.diseases.typhoid

            # Example: check that certain states are mutually exclusive
            # mut_exc_1: no agent can be unexposed AND susceptible AND prepatent...
            mut_exc_1 = ~((typ.unexposed & typ.susceptible & typ.prepatent &
                           typ.acute & typ.subclinical & typ.chronic & typ.recovered).any())

            # Another example for "asymptomatic" vs. "symptomatic"
            mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()

            # Another example: "susceptible" vs. "infected"
            mut_exc_3 = ~(typ.susceptible & typ.infected).any()

            # Another example: "unexposed" vs. "infected"
            mut_exc_4 = ~(typ.unexposed & typ.infected).any()

            if not all([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4]):
                raise ValueError("One or more states that should be mutually exclusive are not.")

            # Check collectively exhaustive
            # e.g. every agent must be in exactly one of these states or dead
            coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                        typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()
            if not coll_exh:
                raise ValueError("One or more agents are not accounted for among the enumerated states.")

        except Exception as E:
            self.success = False
            raise ValueError(f"states_consistency_monitor check failed: {E}")

        return
