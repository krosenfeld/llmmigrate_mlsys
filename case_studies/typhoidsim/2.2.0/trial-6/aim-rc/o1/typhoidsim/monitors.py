# monitors.py
"""
Define "passive" observation (monitoring) methods that do not alter the course
of a simulation or a disease. These classes derive from starsim's Analyzer
and are executed at a specific part of theworkflow.

This module distinguishes classes that only subsample or aggregate simulated
data (Monitors), from classes that could incorporate external data for
calibration or optimization. Only the former are included here.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


#-------------------------------------------------------------------------
# Local Utility Functions (replacing typhoidsim.utils usage)
#-------------------------------------------------------------------------

def generate_age_bin_labels(bins):
    """
    Generate default age bin labels such as "0-4", "4-8", etc.
    """
    labels = []
    for i in range(len(bins) - 1):
        lb = bins[i]
        ub = bins[i+1]
        labels.append(f"{lb:g}-{ub:g}")
    return labels


def get_attr_vals(sim, attrpath, attrname):
    """
    Retrieve an attribute from the sim. The path is a tuple like ("people",)
    or ("diseases", "typhoid").
    """
    if not isinstance(attrpath, (list, tuple)):
        raise ValueError(f"Invalid path: {attrpath}. Must be a list or tuple.")

    # Navigate to the correct object
    if attrpath[0] == "people":
        obj = sim.people
    elif attrpath[0] == "diseases":
        if len(attrpath) < 2:
            raise ValueError(f"Diseases path must specify disease name; got {attrpath}")
        disease_name = attrpath[1]
        if disease_name not in sim.diseases:
            raise ValueError(f"Cannot find disease '{disease_name}' in sim.diseases")
        obj = sim.diseases[disease_name]
    else:
        raise ValueError(f"Unrecognized path: {attrpath}")

    # Return the named attribute (e.g., "infected", "ti_infected", etc.)
    if hasattr(obj, attrname):
        return getattr(obj, attrname)
    else:
        raise AttributeError(f"Object {obj} does not have attribute {attrname}")


#-------------------------------------------------------------------------
# Base Monitor Class
#-------------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for passive measurements/observation processes. Essentially a
    "persistent" analyzer that does not alter the simulation state.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError("Monitor does not implement plotting by default.")

    def to_df(self):
        raise NotImplementedError("Monitor does not implement to_df by default.")


#-------------------------------------------------------------------------
# histograms_by_age_sex_monitor
#-------------------------------------------------------------------------

class histograms_by_age_sex_monitor(Monitor):
    """
    Records counts by age and sex for each timestep or aggregated over multiple
    timesteps. Good for analyzing age/sex distributions of various states.

    Args:
        age_bins (array): The edges of the age bins (e.g. [0,5,15,25,...]).
        age_bin_labels (list): Labels for age bins; if None, will be auto-generated.
        to_record (dict): A dict of {attrname: path_info}, where path_info is
            e.g. {"path": ("diseases","typhoid")}. If unset, a default set is used.
        record_from (float): Start year for the monitor to record.
        record_until (float): Last year for the monitor to record.
        aggregate_sex (bool): If True, sexes are combined into one group 'b'.
        aggregate_time (str): Aggregation function over time, e.g. "mean", "sum",
            "median", "subsample" to skip any additional time aggregation, etc.
        scaling (float): Scales all histograms by this factor (e.g. 0.45 for 45%).
        resampling_period (float): If using time aggregation (e.g. "mean"), how many
            simulation units to aggregate over.
        name (str): Label for the monitor.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False,
                 aggregate_time=None, scaling=1.0, resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time

        self.scaling = scaling
        self.resampling_period = resampling_period

        self.ti = 0                  # Timestep index for storage
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None            # Final number of timepoints
        self.nags  = None            # Number of age groups
        self.yearvec = None          # Storage for this monitor's year vector
        self.record = None           # Function to record data
        self.agg_func = None         # Aggregation function
        self.sample = None           # Sampling function
        self._apply = None           # Sex-based aggregator function
        self.stock_ntpts = None

        # Intermediate storage with full resolution
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Map of possible aggregations
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period/sim.dt) if self.resampling_period else 1.0
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.dt

        # Build the year vector over which to record
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide sampling function
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # The internal stock array has one entry per sim step within [record_from, record_until]
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Default states if not specified
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            self.to_record = {st: {"path": ("diseases", "typhoid")} for st in states_of_interest}
            self.to_record.update({"alive": {"path": ("people", )}})

        # Prepare outputs
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"'{attrname}' missing 'path' in the `to_record` config dict."
                )
            # Determine labeling for the results
            # If the attribute name starts with "ti_", treat its label as "new_*"
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl

            # Decide sexes recorded
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            # Create intermediate (stock) storage in self.stocks
            # plus final results in self.results
            for sex in sexes:
                label_stock = f"{sex}_{attrlbl}"
                self.stocks += [
                    ss.Result(
                        self.name, label_stock, shape=(self.stock_ntpts, self.nags),
                        dtype=specs.get("dtype", float), scale=False, label=label_stock
                    )
                ]
                self.results += [
                    ss.Result(
                        self.name, label_stock, shape=(self.ntpts, self.nags),
                        dtype=specs.get("dtype", float), scale=True, label=label_stock
                    )
                ]

        # Also store time
        self.results += [
            ss.Result(
                self.name, "yearvec",
                shape=(self.ntpts,), dtype=float,
                scale=False, label="Calendar years (float representation)"
            )
        ]

        # Configure how to update (female+male, or combined)
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Depending on whether we aggregate sexes or not, set different methods
        for 'record' and '_apply'.
        """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Figure out the actual [start, end] interval to track,
        ensuring it's within sim start/stop if not provided.
        """
        start_year = self.record_from
        stop_year = self.record_until
        if start_year is None and stop_year is None:
            start_year, stop_year = sim.pars.start, sim.pars.stop
        elif start_year is not None and stop_year is None:
            start_year = max(start_year, sim.pars.start)
            stop_year  = sim.pars.stop
        elif start_year is None and stop_year is not None:
            stop_year  = min(stop_year, sim.pars.stop)
            start_year = sim.pars.start
        # Now finalize
        self.record_from = start_year
        self.record_until = stop_year
        return

    #----------------------------------
    # Recording logic
    #----------------------------------

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female & male separately in the stock arrays.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated sexes ('b') in the stock arrays.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        For each to_record attribute, compute a histogram by age,
        separated by female (f) and male (m).
        """
        ti = sim.ti
        living = sim.people.alive
        living_males = sim.people.male & living
        living_female = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            # For "ti_*" attributes, each agent has an integer time index at which they started
            # that state. Compare it to the current sim.ti to find who "initiated" at exactly ti.
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_female).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # For booleans, just find those who have True
                f_uids = (vals & living_female).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Combine sexes into one group 'b'.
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

    #----------------------------------
    # Time sampling
    #----------------------------------

    def _default_sampling(self, sim):
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        # Always record, aggregate at finalize
        self._apply(sim)
        self.ti += 1
        return

    #----------------------------------
    # Aggregation
    #----------------------------------

    def aggregate(self, vals):
        """
        If an agg_func is chosen (e.g. sum over multiple timesteps),
        apply it here. Otherwise, just return vals directly.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        # reshape to group blocks of size 'monitor_step'
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            # Perform the aggregation for the main chunk
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            # Then handle leftover at the end
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    #----------------------------------
    # Implementation
    #----------------------------------

    def apply(self, sim):
        """
        Read states from the sim. Called each simulation timestep. If the
        current sim year is within [record_from, record_until], record.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        """
        Store final aggregated results in self.results, e.g. from self.stocks.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        # Add final time vector
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Transform results to a pandas DataFrame, where each row is one
        combination of (timeindex, age_bin).
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            # Shape is (ntpts, nags)
            for ab_idx in range(res_value.shape[1]):
                data_dict = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx+1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data_dict))
        df = pd.concat(dfs, axis=0).reset_index(drop=True)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot selected arrays from the stored results as simple bar plots
        for a chosen set of time indices.

        Args:
            key       (str) : Only plot results whose key contains this substring
            t_index   (int) : If None, picks a random subset of time indices
            fig       (Figure) : if provided, plot on an existing figure
            style     (str) : 'fancy' or 'simple' for quick styling
            fig_kw    (dict): passed to plt.subplots()
            plot_kw   (dict): passed to bar() calls
        """
        # Flatten, ignoring the yearvec
        flat = self.results.flatten()
        if "yearvec" in flat:  # remove spurious key
            flat.pop('yearvec')

        # Basic figure layout
        if fig_kw is None:
            fig_kw = {}
        if plot_kw is None:
            plot_kw = {}

        n_plots = len(flat)
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        default_figsize = np.array([8, 6])
        figsize_factor = max(1.0, min(1.5, (n_cols - 3) / 6 + 1))
        fig_kw.setdefault('figsize', default_figsize * figsize_factor)

        # Time vector
        yearvec = self.yearvec
        if t_index is None:
            # By default, pick up to 5 random time indices
            range_len = len(yearvec) - 1
            how_many = 5 if range_len > 5 else range_len
            t_index = np.random.choice(range_len, how_many, replace=False)

        # Filter out results if a key is provided
        if key is not None:
            flat = {k: v for k, v in flat.items() if (key.lower() in k.lower())}

        # Create figure
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n_plots, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Make plots
            for ax, (k, arr) in zip(axs, flat.items()):
                # arr has shape (ntpts, nags)
                for tid in sorted(t_index):
                    label = f"{yearvec[tid]:.4f}"
                    ax.bar(np.arange(self.nags), arr[tid, :], alpha=0.2, label=f"t={label}", **plot_kw)
                    ax.set_xticks(np.arange(self.nags))
                    ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(k)
                ax.set_xlabel('Age (years)')
                ax.legend()

            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Quick waterfall-like plot showing distribution evolution. Each timepoint
        is offset in the vertical axis. For large time series, use max_timepoints
        to limit the displayed subset.

        Args:
            key (str): Only plot results whose key contains this substring
            max_timepoints (int): how many timepoints to show
            fig (Figure): if provided, use it
            style (str): "fancy", "simple", or None
            fig_kw (dict): passed to plt.subplots()
            plot_kw (dict): for controlling bar or other visuals
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        if "yearvec" in flat:
            flat.pop('yearvec')

        n_plots = len(flat)
        n_cols = int(np.ceil(np.sqrt(n_plots)))
        default_figsize = [8, 6]
        figsize_factor = min(1.5, max(1.0, (n_cols - 3)/6 + 1))
        if fig_kw is None:
            fig_kw = {}
        if plot_kw is None:
            plot_kw = {}
        fig_kw.setdefault('figsize', (default_figsize[0]*figsize_factor, default_figsize[1]*figsize_factor))
        y_scaling = plot_kw.pop('y_scaling', 0.9)

        # Time subset
        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts-1, ntpts, dtype=int)

        # Filter by key
        if key is not None:
            flat = {k: v for k, v in flat.items() if (key.lower() in k.lower())}

        yearvec = self.yearvec
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=n_plots, nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, arr) in zip(axs, flat.items()):
                for idx, t_i in enumerate(t_indices):
                    data_ti = arr[t_i, :]
                    try:
                        # Weighted resamples from the age_bin_centers using the distribution
                        # normalized by its sum
                        if data_ti.sum() <= 0.0:
                            # If no data, skip or place a small text
                            ax.text(0.5, 0.5 + y_scaling*idx, "No Data", ha='center')
                            continue

                        pweights = data_ti / data_ti.sum()
                        ndraws = self.nags * 100
                        resamples = np.random.choice(self.age_bin_centers, size=ndraws, p=pweights)
                        kde = gaussian_kde(resamples)
                        # Evaluate the KDE at each bin center
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx
                        # Plot the bar distribution as well
                        normalized_data = data_ti / data_ti.max()
                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling*idx,
                            kde_data,
                            color='#2f72de', alpha=0.3
                        )
                        ax.bar(
                            self.age_bin_centers,
                            normalized_data,
                            bottom=y_scaling*idx,
                            color='#2f72de',
                            edgecolor='white',
                            alpha=0.3
                        )
                        ax.plot(
                            self.age_bin_centers,
                            kde_data,
                            color='black',
                            alpha=0.7
                        )
                    except Exception as E:
                        ax.text(
                            0.5, 0.5 + y_scaling*idx,
                            f"Error: {str(E)}",
                            ha='center',
                            color='red'
                        )

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                # Mark the y-axis as time
                ax.set_yticks(y_scaling * np.arange(ntpts))
                ax.set_yticklabels([f"{yearvec[t_i]:.2f}" for t_i in t_indices])
                ax.set_ylabel('Time (Year)')
                ax.set_title(res_key)
        sc.figlayout(fig=fig)
        return fig


#-------------------------------------------------------------------------
# states_consistency_monitor
#-------------------------------------------------------------------------

class states_consistency_monitor(Monitor):
    """
    A simple analyzer to check the consistency of disease states over time,
    e.g., that certain booleans do not overlap, or that they are exhaustive.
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
        Example: check that states are mutually exclusive or collectively
        exhaustive. This is purely for demonstration or debugging, so you can
        modify as needed for diseases of interest.
        """
        # For example, assume "typhoid" is the disease name
        if 'typhoid' not in sim.diseases:
            return  # Silently skip if not present
        typ = sim.diseases.typhoid

        # Example set of states that must be exclusive
        # The actual states here are placeholders, can be replaced as needed
        # for a real disease.
        mut_exc_1 = not (typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                         typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = not (typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = not (typ.susceptible & typ.infected).any()
        # and so on...

        # Collectively exhaustive example:
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not mut_exc_1:
            raise ValueError("Multiple states overlap; they're not exclusive (set 1).")
        if not mut_exc_2:
            raise ValueError("Multiple states overlap; they're not exclusive (set 2).")
        if not coll_exh:
            raise ValueError("Overall states are not collectively exhaustive (someone is in no state?).")

        # If anything fails, mark success = False
        self.success = all([mut_exc_1, mut_exc_2, mut_exc_3, coll_exh])
        return