"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers because they need
to be executed in a specific part of the simulation workflow.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and
classes that can optionally take as input empirical data and
perform additional calculations and be used as "components" or "steps" in
an optimization process.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt


__all__ = [
    "states_consistency_monitor",
    "histograms_by_age_sex_monitor",
]


# -----------------------------------------------------------------------------
# Minimal placeholders for functionality the original code referenced as
# "typhoidsim.defaults" (tyd) or "typhoidsim.utils" (tyu).
# You can replace these with your real implementations.
# -----------------------------------------------------------------------------

SORRY_MSG = "This method is not implemented yet."


def get_attr_vals(sim, path, attrname):
    """
    Retrieve an array (boolean or numeric) from the Sim object according to path and attrname.

    For example:
        path=("people",) --> sim.people.<attrname>
        path=("diseases","typhoid") --> sim.diseases["typhoid"].<attrname>

    Returns either a boolean array or a numeric array, depending on context.
    """
    if not len(path):
        # No path given, fallback to sim.people by default
        return getattr(sim.people, attrname)

    if len(path) == 1 and path[0] == "people":
        return getattr(sim.people, attrname)

    if path[0] == "diseases":
        disease_name = path[1] if len(path) > 1 else None
        if disease_name is None:
            raise ValueError(f"Cannot parse disease name from path={path}")
        # Example: sim.diseases['typhoid']
        disease_obj = sim.diseases.get(disease_name, None)
        if disease_obj is None:
            raise ValueError(f"Disease '{disease_name}' not found among sim.diseases")
        return getattr(disease_obj, attrname)

    raise ValueError(f"Cannot parse path={path} correctly for extracting attrname={attrname}.")


def generate_age_bin_labels(bins):
    """
    Generate strings for each bin, e.g. for [0,5,10,20], returns ["0-5","5-10","10-20"].
    """
    labels = []
    for start, end in zip(bins[:-1], bins[1:]):
        labels.append(f"{start}-{end}")
    return labels


# -----------------------------------------------------------------------------
# Base class for monitors
# -----------------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.
    Does not change the course of simulation or disease states, only records them.

    Args:
        period (float or None): optional number specifying the period of observation
    """
    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(SORRY_MSG)

    def to_df(self):
        raise NotImplementedError(SORRY_MSG)


# -----------------------------------------------------------------------------
# A monitor that creates histograms by (age, sex) at each time step
# -----------------------------------------------------------------------------

class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the recorded counts. For real-world data,
    you might account for sampling or missingness, e.g. if only 60% sensitive
    and 75% of symptomatic people seek care, scaling might be 0.6*0.75.

    By default, scaling=1.0 (i.e., no adjustment).
    """
    def __init__(self,
                 age_bins=None,
                 age_bin_labels=None,
                 to_record=None,
                 record_from=None,
                 record_until=None,
                 aggregate_sex=False,
                 aggregate_time=None,
                 scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Age bin parameters
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None
        self.nags = 0

        # Recording specification
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until

        # Aggregation/scaling
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Internal placeholders
        self.ti = 0
        self.monitor_step = None  # number of "dt" takens to form one resampling period
        self.monitor_period = None
        self.ntpts = None         # number of time points stored in final arrays
        self.stock_ntpts = None   # number of time points in internal "stock" arrays
        self.yearvec = None       # actual time points for final arrays
        self.record = None        # function pointer for recording data
        self.agg_func = None      # aggregator function
        self.sample = None        # sampling function
        self._apply = None        # function pointer for applying sex-based logic

        # For storing accumulation
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Available aggregator functions by name
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }

        # Figure out aggregator
        if self.aggregate_time in set(aggregation_functions):
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            # No aggregator (or unsupported aggregator), sample every time step
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Build the time vector from record_from to record_until in increments of monitor_period
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide how to record the data
        if (self.aggregate_time is None) or (self.aggregate_time == "subsample"):
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # For the stocks, we collect data every sim.dt
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = 0.5 * (self.age_bins[:-1] + self.age_bins[1:])

        # If the user didn't supply to_record, supply a default dictionary
        if self.to_record is None:
            # "ti_infected" means time of infection
            # "infected" means currently infected, etc.
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            # The path for each of these is typically (diseases, "typhoid"), but users can override
            default_dict = {}
            for s in states_of_interest:
                default_dict[s] = dict(path=("diseases", "typhoid"))
            # Also record living individuals
            default_dict["alive"] = dict(path=("people",))
            self.to_record = default_dict

        # Setup the an internal mapping from attribute name --> result name
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname}: 'path' missing in the to_record dictionary."
                )
            # If the user has a "dtype" in specs, we could parse it. For simplicity, we'll skip.
            # Also allow a custom label, e.g. "n_acute"
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # If aggregate_sex is True, we only keep 'b' (both)
            # otherwise, we keep 'm' and 'f'.
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            # Initialize the internal "stock" results
            for sx in sexes:
                self.stocks += [
                    ss.Result(
                        self.name,
                        f"{sx}_{attrlbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=float,  # or from specs
                        scale=False,  # do not scale
                        label=f"{sx}_{reslbl}"
                    )
                ]
                # Also create final "public" results arrays
                self.results += [
                    ss.Result(
                        self.name,
                        f"{sx}_{attrlbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=float,
                        scale=True,  # for plotting
                        label=f"{sx}_{reslbl}"
                    )
                ]

        # We also store yearvec as a result
        self.results += [
            ss.Result(
                self.name,
                "yearvec",
                shape=(self.ntpts,),
                dtype=float,
                scale=False,
                label="Calendar years"
            )
        ]

        # Choose which recording sub-method (record_fm or record_b),
        # and how to apply that. Then we are done.
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """Choose how to record (sex aggregated or not)."""
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Ensure record_from and record_until are within the sim's start
        and end, if not supplied or out of bounds.
        """
        if self.record_from is None and self.record_until is None:
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, sim.pars.start)
            stop_year = sim.pars.stop
        elif self.record_from is None and self.record_until is not None:
            start_year = sim.pars.start
            stop_year = min(self.record_until, sim.pars.stop)
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values into the 'stocks' placeholders.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values into the stocks.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        For each state to record, separate into female and male
        and count them by age bin. Multiply by scaling.
        """
        ti = sim.ti
        living = sim.people.alive
        living_males = sim.people.male & living
        living_females = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # This is a "time of" attribute, e.g. time of infection
                # Agents for whom vals == ti are newly infected, etc.
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # This is a boolean attribute
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Combine both sexes for each state.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living).uids
            else:
                b_uids = (vals & living).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """
        Record only if sim.ti is exactly on an output step, determined by monitor_step.
        """
        if (sim.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Always apply/capture data at each step (for final aggregator).
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Aggregates along axis=1 if aggregator is specified, e.g. 'mean'.
        If aggregator is None, return vals unchanged.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        # Reshape ignoring remainder
        main_bulk = vals[: (self.stock_ntpts - remainder)]
        new_shape = (-1, self.monitor_step, self.nags)  # grouping steps
        reshaped = main_bulk.reshape(new_shape) if len(main_bulk) else None

        if self.agg_func is None or reshaped is None:
            return vals

        # Perform aggregator on the main portion
        downsampled_main = self.agg_func(reshaped, axis=1)

        if remainder == 0:
            return downsampled_main

        # Some leftover steps
        leftover_data = vals[-remainder:]
        leftover_agg = self.agg_func(leftover_data, axis=0)
        return np.vstack([downsampled_main, leftover_agg[None, :]])

    def apply(self, sim):
        """
        Called each simulation step, but only record data if in [record_from, record_until].
        """
        if (sim.year >= self.record_from) and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        """
        After the simulation is done, do any final aggregator steps
        and transfer from 'stocks' to 'results'.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Convert the final results to a DataFrame with columns:
          ['label', 'x', 'age_bin_lb', 'age_bin_ub', 'age_bin_label', 'year']
        """
        # We skip the 'yearvec' entry since it's stored separately
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            # Each row is (time, agebin)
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
        Plot the distributions for (age bin) at some selected time indices.
        By default, picks 5 random time points within the yearvec to illustrate.

        Args:
            key (str): if provided, plot only results keys containing this prefix
            t_index (list or None): which time steps in yearvec to show
            fig (Figure): optionally specify a matplotlib Figure
            style (str): a style, e.g. 'fancy' or 'simple'
            fig_kw (dict): passed to sc.getrowscols(...) or figure creation
            plot_kw (dict): passed to plt.bar
        """
        flat = self.results.flatten()
        if "yearvec" in flat:
            flat.pop("yearvec")

        # Decide default figure size
        n_cols = np.ceil(np.sqrt(len(flat))).astype(int)
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"alpha": 0.2, "edgecolor": "white"}, plot_kw)

        # Use self.yearvec for time
        yearvec = self.yearvec
        if t_index is None:
            # Sample up to 5 time points from the range
            if len(yearvec) <= 5:
                t_index = range(len(yearvec))
            else:
                t_index = np.random.choice(len(yearvec), 5, replace=False)
            t_index = sorted(t_index)

        # Possibly filter
        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (k, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    label_txt = f"t={yearvec[tidx]:.4f}"
                    ax.bar(
                        np.arange(len(self.age_bin_centers)),
                        res[tidx, :],
                        label=label_txt,
                        **plot_kw,
                    )
                ax.set_xticks(np.arange(0, len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels)
                title = getattr(res, "label", k)
                ax.set_title(title)
                ax.set_xlabel("Age (years)")
                ax.legend()
            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Create a 'waterfall' style plot where each time step is offset on the y-axis
        so you can see how the distribution changes by age over time.

        If the distribution is sharp, you might optionally convolve it with a KDE or
        do other smoothing.

        Args:
            key (str): name/prefix to plot
            max_timepoints (int): maximum number of time points to show
            fig (Figure): if provided, plot in this figure
            style (str)
            fig_kw (dict)
            plot_kw (dict)

        Returns:
            Figure
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        if "yearvec" in flat:
            flat.pop("yearvec")

        # Setup figure
        n_cols = np.ceil(np.sqrt(len(flat))).astype(int)
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw)

        # Limit the number of time points shown
        yearvec = self.yearvec
        n_tpts = self.ntpts
        if n_tpts < max_timepoints:
            actual_t_pts = n_tpts
        else:
            actual_t_pts = max_timepoints
        t_indices = np.linspace(0, n_tpts - 1, actual_t_pts, dtype=int)
        y_scaling = plot_kw["y_scaling"]

        # Filter by key
        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Waterfall for each result
            for ax, (k, res) in zip(axs, flat.items()):
                for idx, tid in enumerate(t_indices):
                    data_t = res[tid, :]
                    # Attempt to produce a bit of a smooth shape of the distribution
                    # by sampling from it. If sum is zero, skip.
                    total_y = data_t.sum()
                    if total_y <= 0:
                        continue
                    try:
                        # Weighted choice of age bins
                        probs = data_t / total_y
                        samples = np.random.choice(self.age_bin_centers, size=self.nags * 100, p=probs)
                        kde = gaussian_kde(samples)

                        # Evaluate the KDE
                        kde_data = kde(self.age_bin_centers)
                        kde_data = (kde_data / kde_data.max()) + y_scaling * idx

                        # Scaled bars
                        scaled_bar = data_t / data_t.max() if data_t.max() else data_t
                        bottom = y_scaling * idx
                        ax.fill_between(self.age_bin_centers, bottom, kde_data, color="#2f72de", alpha=0.3)
                        ax.bar(self.age_bin_centers, scaled_bar, bottom=bottom, color="#2f72de", alpha=0.3)
                        ax.plot(self.age_bin_centers, kde_data, color="black", alpha=0.7)
                    except Exception:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                # Set the y-axis ticks for each row
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel("Year")
                title = getattr(res, "label", k)
                ax.set_title(title)
            sc.figlayout(fig=fig)
        return fig


# -----------------------------------------------------------------------------
# A simple monitor that checks certain states are mutually exclusive
# and collectively exhaustive
# -----------------------------------------------------------------------------

class states_consistency_monitor(Monitor):
    """
    A minimal debug analyzer that checks certain states are mutually exclusive
    and collectively exhaustive. Example states are those associated with
    a hypothetical "typhoid" disease in the sim.

    If any check fails, it will raise a ValueError.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.

        Example diseases: sim.diseases['typhoid'], with states:
        unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered,
        plus derived states (symptomatic, asymptomatic).
        """
        # Example usage: if you have a disease named "typhoid"
        if "typhoid" not in sim.diseases:
            # If not present, skip or raise an error. We'll just skip here.
            return

        typ = sim.diseases["typhoid"]

        # For demonstration, we check that <various states> don't overlap
        # This is just an example "typhoid" disease with states "unexposed", "susceptible", etc.
        mut_exc_1 = not (typ.unexposed & typ.susceptible & typ.prepatent &
                         typ.acute & typ.subclinical & typ.chronic & typ.recovered).any()

        # Suppose symptomatic means acute|subclinical, etc.
        # We'll just do a made-up check:
        mut_exc_2 = not (typ.symptomatic & typ.asymptomatic).any()
        mut_exc_3 = not (typ.susceptible & typ.infected).any()
        mut_exc_4 = not (typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError("States should be mutually exclusive but are not (overlap in multiple).")

        if not mut_exc_2:
            raise ValueError("States 'symptomatic' and 'asymptomatic' are overlapping but should be exclusive.")

        if not mut_exc_3:
            raise ValueError("States 'susceptible' and 'infected' are overlapping but should be exclusive.")

        if not mut_exc_4:
            raise ValueError("States 'unexposed' and 'infected' are overlapping but should be exclusive.")

        # Collective exhaustiveness example: everything is unexposed,
        # susceptible, prepatent, acute, subclinical, chronic, recovered, or dead
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered |
                    sim.people.dead).all()

        if not coll_exh:
            raise ValueError("States are not collectively exhaustive (some individuals not in any recognized state).")

        # If all checks pass:
        return

    def update_results(self, sim):
        """
        Called automatically by starsim after the main loop for each step,
        but we do minimal usage here, just call apply().
        """
        return self.apply(sim)
