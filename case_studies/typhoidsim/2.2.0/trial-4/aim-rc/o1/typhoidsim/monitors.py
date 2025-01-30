"""
Defines "passive" observation methods (monitors) that do not interfere with the
course of a disease or a simulation. These classes are derived from starsim's
Analyzer class and execute at a specific part of the simulation workflow.

They are functionally distinct from interventions since they only record
information without modifying the simulation state.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ["Monitor", "histograms_by_age_sex_monitor", "states_consistency_monitor"]


def generate_age_bin_labels(bins):
    """
    Generate readable age bin labels, e.g. [0,5,10] -> ['0-5', '5-10'].

    Args:
        bins (array): The edges of the age bins (e.g., [0,5,10,15]).

    Returns:
        labels (list): A list of string labels corresponding to each bin.
    """
    labels = []
    for i in range(len(bins) - 1):
        labels.append(f"{bins[i]}-{bins[i+1]}")
    return labels


def get_attr_vals(sim, path, attrname):
    """
    Retrieve attribute values from the sim based on a path specification.

    The path is assumed to be a tuple of strings indicating which part of the sim
    (e.g., "people", or "diseases", etc.) to look up. Then within that object,
    the code retrieves the attribute named by attrname.

    Args:
        sim (ss.Sim): The simulation object.
        path (tuple of str): The path specifying where to retrieve values from.
                             Typically something like ("people",) or ("diseases", "typhoid").
        attrname (str): The name of the attribute to retrieve.

    Returns:
        The relevant array or data from the sim if found.

    Example:
        path = ("people",)
        attrname = "alive"
        -> returns sim.people.alive

        path = ("diseases", "typhoid")
        attrname = "infected"
        -> returns sim.diseases["typhoid"].infected
    """
    if not path:
        raise ValueError("Empty path provided; cannot retrieve attribute.")
    root = path[0].lower()

    if root == "people":
        container = sim.people
    elif root == "diseases":
        if len(path) < 2:
            raise ValueError(f"Diseases path must include disease key, e.g. ('diseases','mydisease'), got {path}")
        disease_key = path[1]
        container = sim.diseases[disease_key]
    else:
        errormsg = f"Path '{path}' not recognized. Valid options are ('people',) or ('diseases','<diseasename>')."
        raise ValueError(errormsg)

    # Finally, retrieve the actual attribute
    vals = getattr(container, attrname)
    return vals


class Monitor(ss.Analyzer):
    """
    Base class for passive measurement / observation processes.

    "Monitors" are analyzers that purely record or subsample data without
    intervening in the simulation.

    Args:
        period (float): Optional argument for measurement interval; usage is up to the subclass.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts. Override in subclasses if needed.
        """
        super().init_pre(sim)
        return

    def plot(self):
        """
        Plot data collected by this monitor. By default, not implemented.
        """
        raise NotImplementedError("Plot is not implemented for the base Monitor class.")

    def to_df(self):
        """
        Convert data collected by this monitor to a DataFrame. By default, not implemented.
        """
        raise NotImplementedError("to_df() is not implemented for the base Monitor class.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age/sex over time, optionally aggregating across
    sexes and over user-specified time intervals.

    By default, each time step is recorded individually (i.e. "subsample" approach).
    However, if 'aggregate_time' is a function such as "mean", all steps within
    each period are aggregated.

    This monitor can handle multiple states (e.g., infected, recovered) that are
    stored in a dictionary "to_record", mapping the name of the attribute to record
    to a dictionary specifying its path in the sim.

    "scaling" can serve as a multiplicative factor, e.g. for partial sampling
    or imperfect disease detection.

    Args:
        age_bins (array): Edges of the age bins, e.g. [0,5,10,20,50].
        age_bin_labels (list): Optional custom labels for each age bin.
        to_record (dict): A dictionary describing which attributes to record from the sim.
                          Example:
                            {
                                'infected': {'path': ('diseases','typhoid')},
                                'alive': {'path': ('people',)}
                            }
        record_from (float): Start year for recording.
        record_until (float): End year for recording.
        aggregate_sex (bool): If true, merges male/female into a single sex category "b".
        aggregate_time (str): Time aggregation type. Options: None, 'mean', 'min', 'max',
                              'median', 'sum', 'subsample'.
        scaling (float): Multiplier for recorded counts (default 1.0).
        resampling_period (float): For aggregated data, how often to aggregate.
        name (str): Optional label for this monitor.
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
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.array([0, 5, 10, 15, 20, 65])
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
        self.ti = 0  # For indexing the internal arrays

        # Used to define how often to record, retrieve, or aggregate
        self.monitor_step = None
        self.monitor_period = None
        self.yearvec = None
        self.ntpts = None
        self.nags = None
        self.stock_ntpts = None  # internal # timesteps used to store "stock" arrays

        # Mapping from attribute name to the final stored result label
        self.attrname_to_stockname = {}
        # Internal containers for temporary storage of data, final results, aggregator
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stocks = ss.Results(self.name)

        return

    def init_pre(self, sim):
        super().init_pre(sim)

        # Decide how frequently to record/aggregate
        self.set_observation_interval(sim)
        agg_map = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None,
        }
        if self.aggregate_time in agg_map:
            self.agg_func = agg_map[self.aggregate_time]
        else:
            self.aggregate_time = None  # Fallback: no aggregation

        # For aggregator, how many steps fit in each aggregator window?
        if self.aggregate_time and self.aggregate_time != "subsample":
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Construct final time vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Distinguish between the final shape (ntpts) and the internal "stock" shape (stock_ntpts)
        if self.aggregate_time in (None, "subsample"):
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # The stock array must store all the dt timesteps across the same range
            dt_year_range = sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt)
            self.stock_ntpts = len(dt_year_range)

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        # Create a label-to-index mapping
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}

        # Default states if no custom dictionary was supplied (example usage)
        if self.to_record is None:
            # Example states of interest
            states_of_interest = [
                "ti_infected", "infected", "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic", "ti_recovered", "recovered"
            ]
            self.to_record = {}
            for state in states_of_interest:
                self.to_record[state] = {"path": ("diseases", "typhoid")}
            self.to_record["alive"] = {"path": ("people",)}

        # Initialize results objects
        self._init_results_objects(sim)
        # Configure whether to record aggregated sexes or separate
        self.configure_recording_functions()
        return

    def _init_results_objects(self, sim):
        """
        Create the placeholders in self.stocks and self.results for storing data.
        Called by init_pre().
        """
        for attrname, specs in self.to_record.items():
            # Validate that 'path' is provided:
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record {attrname} because 'path' is missing in the to_record specification."
                )
            # If user wants a custom label or dtype, get it
            res_dtype = specs.get("dtype", float)
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # For each sex, create internal "stock" result arrays
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]
            for sex in sexes:
                stkey = f"{sex}_{attrlbl}"
                # Internal stock arrays with length=self.stock_ntpts
                self.stocks += [
                    ss.Result(
                        module=self.name,
                        name=stkey,
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    )
                ]
                # Final results arrays with length=self.ntpts
                self.results += [
                    ss.Result(
                        module=self.name,
                        name=stkey,
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    )
                ]

        # Also store the year vector
        self.results += [
            ss.Result(module=self.name, name="yearvec",
                      shape=(self.ntpts,), dtype=float, scale=False,
                      label="Calendar years (float representation")),
        ]
        return

    def configure_recording_functions(self):
        """ Decide how to record: separate sexes or aggregated. """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Ensures record_from/record_until are set to valid values within
        the sim's time boundaries.
        """
        start_sim = sim.pars.start
        stop_sim = sim.pars.stop

        if self.record_from is None and self.record_until is None:
            start_year = start_sim
            stop_year = stop_sim
        elif self.record_from is not None and self.record_until is None:
            start_year = max(self.record_from, start_sim)
            stop_year = stop_sim
        elif self.record_from is None and self.record_until is not None:
            start_year = start_sim
            stop_year = min(self.record_until, stop_sim)
        else:
            start_year = self.record_from
            stop_year = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record separate female/male results for the current time index (self.ti).
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated "both sexes" results for the current time index (self.ti).
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Retrieve states separately for female and male alive agents, then histogram by age.
        """
        ti = sim.ti
        living = sim.people.alive
        m_inds = sim.people.male & living
        f_inds = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            vals = get_attr_vals(sim, specs["path"], attrname)
            # If it's time-indexed like "ti_*", then interpret as newly occurred
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & f_inds).uids
                m_uids = ((vals == ti) & m_inds).uids
            else:
                f_uids = (vals & f_inds).uids
                m_uids = (vals & m_inds).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Retrieve states collectively for all alive agents, then histogram by age.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            vals = get_attr_vals(sim, specs["path"], attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living).uids
            else:
                b_uids = (vals & living).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """ Simply record at intervals: if it's time to record, do so and increment ti. """
        if (sim.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        For aggregated data, store at every step, then at finalize time
        apply the aggregator.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Given a 2D array (time x agegroup), apply the aggregator if defined.
        Otherwise return as-is.

        If leftover steps exist that don't fit neatly into a multiple
        of self.monitor_step, they are aggregated as well.
        """
        if self.agg_func is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: (self.stock_ntpts - remainder)].reshape(-1, self.monitor_step, self.nags)
        main_agg = self.agg_func(reshaped_data, axis=1)  # shape => (# intervals) x (# age groups)
        if remainder == 0:
            return main_agg
        else:
            leftover = vals[-remainder:]
            leftover_agg = self.agg_func(leftover, axis=0)
            return np.vstack([main_agg, leftover_agg[None, :]])

    def apply(self, sim):
        """
        Called at each simulation step. Conditionally record data if within
        the specified observation window.
        """
        if (sim.year >= self.record_from) and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Called at the end of the simulation. If aggregator is used, compute final
        results. Then transfer results from self.stocks -> self.results.
        """
        for stock_name in self.stocks:
            if stock_name not in self.results:
                continue
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Transform results to a Pandas DataFrame with columns:
          - label: e.g. "f_n_infected"
          - x: data values
          - age_bin_lb
          - age_bin_ub
          - age_bin_label
          - year: time
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            if not isinstance(res_value, ss.Result):
                continue
            shape = res_value.values.shape
            if len(shape) != 2:
                continue

            # age bins => dimension 1; time => dimension 0
            for ab_idx in range(shape[1]):
                subdata = res_value[:, ab_idx]
                data_dict = {
                    "label": res_name,
                    "x": subdata,
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.results["yearvec"][:],
                }
                dfs.append(pd.DataFrame(data_dict))
        if dfs:
            df = pd.concat(dfs, axis=0).reset_index(drop=True)
        else:
            df = pd.DataFrame()
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot histograms by age group at different timepoints.

        By default, picks up to 5 random timepoints to show if t_index is not specified.
        """
        flat = self.results.flatten()
        if "yearvec" in flat:
            yearvec = flat["yearvec"]
        else:
            yearvec = np.arange(self.ntpts)

        # Remove yearvec from the plotting dictionary
        if "yearvec" in flat:
            flat.pop("yearvec")

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts(dict(figsize=figsize), fig_kw)
        plot_kw = sc.mergedicts(dict(lw=2), plot_kw)

        if t_index is None:
            n_possible = len(yearvec)
            n_show = 5 if n_possible > 5 else n_possible
            t_index = np.random.choice(n_possible, n_show, replace=False)

        # Filter by key if provided
        if key is not None:
            # Keep items whose name contains the key
            flat = {k: v for k, v in flat.items() if (key in k)}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res) in zip(axs, flat.items()):
                # Pick the result array
                arr = np.array(res)
                for tidx in sorted(t_index):
                    # Ensure tidx is valid
                    if tidx >= arr.shape[0]:
                        continue
                    yvals = arr[tidx, :]
                    label = f"t={yearvec[tidx]:.2f}"
                    ax.bar(
                        x=np.arange(len(self.age_bin_centers)),
                        height=yvals,
                        label=label,
                        alpha=0.3,
                    )
                ax.set_xticks(np.arange(len(self.age_bin_centers)))
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_xlabel("Age (years)")
                ax.set_ylabel("Counts")
                ax.set_title(getattr(res, "label", res_key))
                ax.legend()

            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None,
                       style='fancy', fig_kw=None, plot_kw=None):
        """
        Create a "waterfall" style plot to visualize the distribution of the
        recorded metric over time. Each time step is plotted on a separate
        horizontal offset, so you can see how the shape of the distribution
        changes over time.

        Mechanics:
          - Possibly uses kernel smoothing to highlight shape.
          - Bars or lines representing the distribution at each time point.

        Args:
            key        (str) : results key to plot
            max_timepoints (int): maximum number of timepoints to show (default=16)
            fig        (Figure): if provided, plot into existing figure
            style      (str)   : the plotting style
            fig_kw     (dict)  : figure creation parameters
            plot_kw    (dict)  : plot style parameters

        Returns:
            fig (Figure)

        Note: This method is somewhat more illustrative than "plot()" if you
        want to see how the entire distribution changes across several time points.
        """
        from scipy.stats import gaussian_kde  # For smoothing

        flat = self.results.flatten()
        yearvec = flat.pop("yearvec", None)
        if yearvec is None:
            yearvec = np.arange(self.ntpts)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts(dict(figsize=figsize), fig_kw)
        default_pk = dict(lw=2, y_scaling=0.8)
        plot_kw = sc.mergedicts(default_pk, plot_kw)

        # Decide how many timepoints to display
        if self.ntpts < max_timepoints:
            t_indices = np.arange(self.ntpts)
        else:
            t_indices = np.linspace(0, self.ntpts - 1, max_timepoints, dtype=int)

        # Optionally filter by key
        if key is not None:
            flat = {k: v for k, v in flat.items() if key in k}

        y_scaling = plot_kw.pop("y_scaling")

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res_val) in zip(axs, flat.items()):
                arr = np.array(res_val)
                for idx, ti in enumerate(t_indices):
                    if ti >= arr.shape[0]:
                        continue
                    data_ti = arr[ti, :]
                    offset = idx * y_scaling

                    # Attempt to create a synthetic distribution of ages weighted by the histogram
                    total = data_ti.sum()
                    if total <= 0:
                        # no data to show
                        continue
                    weights = data_ti / total
                    try:
                        sample_size = max(1, self.nags * 20)
                        resamples = np.random.choice(
                            self.age_bin_centers, size=sample_size, p=weights
                        )
                        kde = gaussian_kde(resamples)
                        kde_vals = kde(self.age_bin_centers)
                        kde_vals = kde_vals / np.max(kde_vals) + offset
                        # Plot
                        ax.fill_between(
                            self.age_bin_centers,
                            offset,
                            kde_vals,
                            color="#2f72de",
                            alpha=0.3,
                        )
                        ax.plot(self.age_bin_centers, kde_vals, color="black", alpha=0.7)
                        # bar reference
                        norm_vals = data_ti / (data_ti.max() or 1.0)
                        ax.bar(
                            self.age_bin_centers,
                            norm_vals,
                            bottom=offset,
                            color="#2f72de",
                            alpha=0.3,
                            edgecolor="white",
                        )
                    except Exception:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                # Y-axis is effectively the "time" dimension
                # We set ticks to match the selected t_indices
                ax.set_yticks([i * y_scaling for i in range(len(t_indices))])
                times_str = [f"{yearvec[i]:.2f}" for i in t_indices]
                ax.set_yticklabels(times_str)
                ax.set_ylabel("Time index (waterfall offset)")
                ax.set_title(f"{getattr(res_val, 'label', res_key)}")

            sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    Example analyzer to do a consistency check on certain states. By default,
    looks for a hypothetical disease with states:
        unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered

    If these states do not exist or are not set up as exclusive and collectively
    exhaustive, raises errors. This is purely an example for debugging.
    """

    def __init__(self, *args, disease_key="typhoid", **kwargs):
        """
        Args:
            disease_key (str): The name of the disease to validate in sim.diseases[disease_key].
        """
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        self.disease_key = disease_key
        return

    def apply(self, sim):
        """
        Called each step. By default, do nothing. In this example, the check is done once
        at finalize time or for each step depending on the user preference.
        """
        return

    def finalize_results(self):
        """
        Perform the state check at the end of the simulation. If the disease or states
        do not exist, or are not properly exclusive, raises an error.
        """
        disease = sim.diseases.get(self.disease_key, None)
        if disease is None:
            raise ValueError(
                f"states_consistency_monitor could not find disease '{self.disease_key}' in sim.diseases"
            )
        # Example states referencing typical "typhoid-like" progression
        try:
            checks = []
            # 1) Mutually exclusive states
            # Combined Boolean must not have any agent belonging to multiple simultaneously
            me1_arr = (
                disease.unexposed
                & disease.susceptible
                & disease.prepatent
                & disease.acute
                & disease.subclinical
                & disease.chronic
                & disease.recovered
            )
            checks.append(~me1_arr.any())

            me2_arr = disease.asymptomatic & disease.symptomatic
            checks.append(~me2_arr.any())

            me3_arr = disease.susceptible & disease.infected
            checks.append(~me3_arr.any())

            me4_arr = disease.unexposed & disease.infected
            checks.append(~me4_arr.any())

            # 2) Collectively exhaustive => every agent must be in at least one state
            living = sim.people.alive
            combine_arr = (
                disease.unexposed
                | disease.susceptible
                | disease.prepatent
                | disease.acute
                | disease.subclinical
                | disease.chronic
                | disease.recovered
                | ~living  # i.e. dead
            )
            checks.append(combine_arr.all())

            if not all(checks):
                self.success = False
                raise ValueError("One or more consistency checks on disease states have failed.")
        except AttributeError as E:
            raise ValueError(
                f"The disease '{self.disease_key}' is missing one or more expected states. "
                f"States must be boolean arrays named e.g. 'unexposed', 'susceptible', etc.\n{E}"
            )
        super().finalize_results()
        return

    def to_df(self):
        """
        Return a simple DataFrame with a single row indicating success/failure.
        """
        return pd.DataFrame({"monitor": [self.name], "success": [self.success]})