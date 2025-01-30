"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers since they need to be executed
in a specific part of the simulation workflow.

This module exists to emphasize a functional distinction between classes that only
subsample and/or aggregate simulated data (monitors), and classes that can optionally
take in empirical data and perform additional calculations.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


# ---------------------------------------------------------------------
# Utility placeholders (replacing typhoidsim.utils calls)
# ---------------------------------------------------------------------

# A simple function to generate human-readable age bin labels given age bin edges
def generate_age_bin_labels(bins):
    """
    Given an array of bin edges, return a list of string labels describing them.

    Example:
        If bins = [0, 10, 20, 30], returns ['0-10','10-20','20-30']
    """
    labels = []
    for i in range(len(bins) - 1):
        low = bins[i]
        high = bins[i + 1]
        labels.append(f"{low}-{high}")
    return labels


# A function to retrieve an attribute from a sim object using a "path" definition
def get_attr_vals(sim, path, attrname):
    """
    Retrieve values of an attribute from the sim object using a path.

    path is expected to be a tuple, e.g. ("diseases", "typhoid")
    attrname is the name of the attribute, e.g. "infected", "ti_infected", etc.

    Behavior example:
        if path = ("people", ), we do sim.people.<attrname>
        if path = ("diseases", "typhoid"), we do sim.diseases.typhoid.<attrname>
    """
    if not path:
        # No path given, assume root sim attribute
        return getattr(sim, attrname)

    first = path[0]
    if first == "people":
        # e.g. path=("people",), just read from sim.people
        return getattr(sim.people, attrname)

    elif first == "diseases":
        # e.g. path=("diseases","typhoid"), so read from sim.diseases['typhoid']
        if len(path) < 2:
            raise ValueError(f"Invalid path={path}; must specify sub-key for 'diseases'.")
        disease_name = path[1]
        disease = sim.diseases.get(disease_name)
        if disease is None:
            raise ValueError(f"Could not find disease '{disease_name}' in sim.diseases.")
        return getattr(disease, attrname)

    # If needed, extend logic to handle other path cases, e.g. ("networks", "abc"), etc.
    else:
        # For now, treat first-level attribute
        obj = getattr(sim, first, None)
        if obj is None:
            raise ValueError(f"Could not find {first} on sim.")
        return getattr(obj, attrname)


# A placeholder for a "sorry message" used in placeholders
sorry_msg = "Not implemented in this example."


# ---------------------------------------------------------------------
# Base monitor class
# ---------------------------------------------------------------------

class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float/None): Not used in this example but can be extended to control how often to record.
    """

    def __init__(self, period=None, **kwargs):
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


# ---------------------------------------------------------------------
# Histograms by age/sex monitor
# ---------------------------------------------------------------------

class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, scaling=1.0 for perfect sampling. If you have
    partial or uncertain sampling, you can provide a scaling factor
    (e.g., 0.6 * 0.75 = 0.45), etc.

    Args:
        age_bins (array): Bin edges for age groups
        age_bin_labels (list): Labels for each bin; if None, automatically generated
        to_record (dict): Mapping from attribute name => dict with at least "path" key
        record_from (float): Start year to record
        record_until (float): End year to record
        aggregate_sex (bool): If True, lumps F and M together
        aggregate_time (str): e.g. "mean", "sum", "subsample" to control how time binning is done
        scaling (float): Factor to scale the final counts
        resampling_period (float): When using aggregated time, controls how often data are aggregated
        name (str): The name for the monitor
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins)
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
        self.ti = 0

        # Internally used
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags  = None
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)  # Temporary storage of raw data
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Mapping from string => aggregator
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }

        # Decide on time aggregation
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide how to record: direct or aggregated
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # The "stock" array is stored at each dt, so we have more points
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.dt)
            )

        # Age bins
        self.nags = len(self.age_bins) - 1

        # If no labels are provided, auto-generate them
        if self.age_bin_labels is None:
            self.age_bin_labels = generate_age_bin_labels(self.age_bins)

        # Mapping from label -> index
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[0:-1] + self.age_bins[1:]) / 2.0

        # If caller didn't specify "to_record", create some defaults
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered"
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            # Also record "alive" from people
            alive_dict = dict(alive=dict(path=("people", )))
            self.to_record.update(alive_dict)

        # We need to track a separate set of arrays for each "to_record" variable,
        # for both sexes or aggregated.
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Will not record `{attrname}` because 'path' is missing in the `to_record` item."
                )

            # Possibly define a label or a default
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl  # e.g. "ti_acute" -> "new_acute"

            if self.aggregate_sex:
                # "b" for both sexes
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                # Create the "stock" as well as final "results"
                self.stocks += [
                    ss.Result(
                        name=self.name,
                        label=f"{sex}_{reslbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=float,
                        scale=False
                    ),
                ]
                self.results += [
                    ss.Result(
                        name=self.name,
                        label=f"{sex}_{reslbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=float,
                        scale=True
                    ),
                ]

        # Also store the yearvec in results
        self.results += [
            ss.Result(
                name=self.name,
                label="yearvec",
                shape=(self.ntpts,),
                dtype=float,
                scale=False
            ),
        ]

        # Decide on method for recording
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Decide on how to record: whether to store sexes separately or aggregated.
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
        Set the actual start/stop of the observation period, ensuring
        it does not exceed the sim's start/end.
        """
        sim_start = sim.pars.start
        sim_end   = sim.pars.stop  # or sim.pars.end
        start_year = self.record_from if self.record_from is not None else sim_start
        stop_year  = self.record_until if self.record_until is not None else sim_end
        if start_year < sim_start:
            start_year = sim_start
        if stop_year > sim_end:
            stop_year = sim_end
        self.record_from = start_year
        self.record_until = stop_year
        return

    # ------------------------------------
    # Methods to record data
    # ------------------------------------

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Records two separate arrays for F and M.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Records a single array for both sexes combined.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    # ------------------------------------
    # Methods to actually compute new or active states
    # ------------------------------------

    def _apply_individual_sexes(self, sim):
        """
        Compute histograms for female/male separately.
        """
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                # This means "time of infection" or "time of event" = current ti
                f_uids = ((vals == ti) & living_femal).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # Means the attribute is a boolean array
                f_uids = (vals & living_femal).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(
                sim.people.age[f_uids],
                bins=self.age_bins
            )[0]
            m_vals = self.scaling * np.histogram(
                sim.people.age[m_uids],
                bins=self.age_bins
            )[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Compute histograms for both sexes aggregated.
        """
        ti = sim.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            b_vals = self.scaling * np.histogram(
                sim.people.age[b_uids],
                bins=self.age_bins
            )[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    # ------------------------------------
    # For controlling how recording is sampled
    # ------------------------------------

    def _default_sampling(self, sim):
        """
        Takes one sample at intervals corresponding to monitor_step timesteps.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Record every timestep, but combine them later in finalize_results().
        """
        self._apply(sim)
        self.ti += 1
        return

    # ------------------------------------
    # Utilities
    # ------------------------------------

    def aggregate(self, vals):
        """
        Perform final time aggregation over the stock arrays, if needed.
        """
        if self.aggregate_time is None:
            return vals
        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    # ------------------------------------
    # Main star methods for Analyzers
    # ------------------------------------

    def apply(self, sim):
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def finalize_results(self):
        # Move from self.stocks[...] => self.results[...], possibly aggregating
        for stock_name in self.stocks:
            if stock_name not in self.results:
                continue
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        # Also record time
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Convert results into a single pd.DataFrame with columns:
            ["label", "x", "age_bin_lb", "age_bin_ub", "age_bin_label", "year"]

        where "x" is the numeric value at each time/age bin.
        """
        df_list = []
        # Ensure we have a yearvec
        yearcount = len(self.results["yearvec"]) if "yearvec" in self.results else 0

        for res_name, res_value in self.results.items():
            # skip the yearvec itself
            if res_name == "yearvec":
                continue
            shape = res_value.shape
            if len(shape) != 2 or shape[1] != self.nags:
                continue

            # For each age bin
            for ab_idx in range(shape[1]):
                data_dict = {
                    "label": [res_name] * yearcount,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": [self.age_bin_labels[ab_idx]] * yearcount,
                    "year": self.results["yearvec"][:],
                }
                df_list.append(pd.DataFrame(data_dict))

        if len(df_list) > 0:
            df = pd.concat(df_list, axis=0)
        else:
            df = pd.DataFrame()
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot results from the monitor after the simulation has run.

        Args:
            key (str): filter results by name (e.g., "f_n_acute") if you'd like
            t_index (int/list): where in self.yearvec to plot; if None, picks ~5 random points
            fig (Figure): optional existing figure handle
            style (str): style to pass through sc.options.with_style()
            fig_kw (dict): any Figure creation kwargs
            plot_kw (dict): any bar-plot creation kwargs
        """
        # Flatten and remove yearvec
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        fig_kw  = sc.mergedicts({'figsize': (8, 6)}, fig_kw)
        plot_kw = sc.mergedicts({'alpha': 0.2}, plot_kw)

        yearvec = self.yearvec
        if t_index is None:
            # pick up to 5 random points in the yearvec
            length = len(yearvec)
            picks = min(5, length)
            t_index = np.random.choice(length, picks, replace=False)

        # Filter by key
        if key is not None:
            new_flat = {}
            for k, v in flat.items():
                if key.lower() in k.lower():
                    new_flat[k] = v
            flat = new_flat

        n_plots = len(flat)
        ncols = int(np.ceil(np.sqrt(n_plots)))
        nrows = int(np.ceil(n_plots / ncols))

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = plt.subplots(nrows=nrows, ncols=ncols, **fig_kw)
                axs = np.ravel([axs])  # flatten array of axes
            else:
                axs = fig.axes
                if not sc.isiterable(axs):
                    axs = [axs]

            for ax, (k, arr) in zip(axs, flat.items()):
                # For each time index
                for tid in sorted(t_index):
                    if tid < arr.shape[0]:
                        # bar plot based on the distribution across age bins
                        ax.bar(
                            np.arange(self.nags),
                            arr[tid, :],
                            **plot_kw,
                            label=f"{yearvec[tid]:.4f}"
                        )
                        ax.set_xticks(np.arange(self.nags))
                        ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(k)
                ax.legend()

            for leftover_ax in axs[len(flat):]:
                leftover_ax.set_visible(False)

            sc.figlayout(fig=fig)

        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Example "waterfall" style plot:
        For multiple timepoints, displays the distribution of this quantity across age bins.
        Some code uses kernel density fitting to create a more stylized chart.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop('yearvec', None)

        fig_kw  = sc.mergedicts({'figsize': (8, 6)}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0,  self.ntpts - 1, ntpts, dtype=int)
        yearvec = self.yearvec
        y_scaling = plot_kw['y_scaling']

        if key is not None:
            new_flat = {}
            for k, v in flat.items():
                if key.lower() in k.lower():
                    new_flat[k] = v
            flat = new_flat

        n_plots = len(flat)
        if fig is None:
            fig, axs = sc.getrowscols(n=n_plots, nrows=1, make=True, **fig_kw)
            if isinstance(axs, np.ndarray):
                axs = axs.flatten()
        else:
            axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

        # Actually do the plotting
        for ax, (k, arr) in zip(axs, flat.items()):
            # For each time index
            for i, ti in enumerate(t_indices):
                data_ti = arr[ti, :]
                # Build a sample from the discrete distribution across age_bin_centers
                total_val = data_ti.sum()
                if total_val == 0:
                    continue
                pvals = data_ti / total_val
                try:
                    resamples = np.random.choice(self.age_bin_centers, size=self.nags * 50, p=pvals)
                    kde = gaussian_kde(resamples)
                    kde_data = kde(self.age_bin_centers)
                    kde_data = kde_data / kde_data.max() + y_scaling * i
                    # data_ti in normalized form for bar
                    norm_data_ti = (data_ti / data_ti.max()) if data_ti.max() > 0 else data_ti

                    ax.fill_between(
                        self.age_bin_centers,
                        y_scaling * i,
                        kde_data,
                        alpha=0.3
                    )
                    ax.bar(
                        self.age_bin_centers,
                        norm_data_ti,
                        bottom=y_scaling * i,
                        alpha=0.3,
                        edgecolor="white"
                    )
                    ax.plot(self.age_bin_centers, kde_data)

                except Exception:
                    # In case there's not enough data
                    pass

            ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
            ax.set_xlabel("Age (years)")
            ax.set_yticks(y_scaling * np.arange(len(t_indices)))
            ax.set_yticklabels(yearvec[t_indices])
            ax.set_ylabel("Year")
            ax.set_title(k)

        sc.figlayout(fig=fig)
        return fig


# ---------------------------------------------------------------------
# States consistency monitor
# ---------------------------------------------------------------------

class states_consistency_monitor(Monitor):
    """
    Example analyzer to check disease states for consistency.
    Useful primarily for debugging a set of disease states that should be
    mutually exclusive, collectively exhaustive, etc.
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
        Checks states that should be mutually exclusive and collectively exhaustive.
        Example references a hypothetical "typhoid" disease in sim.diseases.
        """
        if not hasattr(sim.diseases, 'typhoid'):
            # If there's no "typhoid" disease, skip checks
            return

        typ = sim.diseases.typhoid

        # Example checks:
        one = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                typ.subclinical & typ.chronic & typ.recovered).any()
        two = ~(typ.asymptomatic & typ.symptomatic).any()
        thr = ~(typ.susceptible & typ.infected).any()
        fou = ~(typ.unexposed & typ.infected).any()

        if not one:
            raise ValueError(
                'Boolean States should be mutually exclusive but are not.')
        if not two:
            raise ValueError(
                'States symptomatic and asymptomatic should be mutually exclusive but are not.')
        if not thr:
            raise ValueError(
                'States susceptible and infected should be mutually exclusive but are not.')
        if not fou:
            raise ValueError(
                'States unexposed and infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        collective = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                      typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
                      ).all()

        if not collective:
            raise ValueError(
                'States should be collectively exhaustive but are not.')

        self.success &= all([one, two, thr, fou, collective])
        return

