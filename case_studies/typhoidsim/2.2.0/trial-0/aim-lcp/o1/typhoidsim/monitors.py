"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are similar to "Analyzers" in purpose, but here are simply
defined as starsim Modules since the new starsim no longer includes an
"Analyzer" base class. They are executed in a specific part of
the simulation workflow, typically once per timestep (step) and again at
finalization.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (called "monitors" here),
and classes that can optionally take empirical data as input and
perform additional calculations or be used as "components" or "steps" in
an optimization process.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Module):
    """
    Base class for passive measurement / observation processes. In older
    versions of starsim, this would have been an "Analyzer."

    Subclass and define methods to record or sample from the simulation
    each timestep without interfering with the simulation itself.

    Args:
        period (float): an optional interval for how frequently to record data,
                        defaults to None if not used.
    """
    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Called before the start of the simulation,
        after the sim is initialized but before timesteps begin.
        """
        super().init_pre(sim)
        return

    def step(self):
        """
        Called once per simulation timestep.
        Subclasses should override this method and record or sample data here.
        """
        pass

    def finalize(self):
        """
        Called at the end of the simulation to finalize any results
        or do any final aggregation. Subclasses should override.
        """
        pass

    def plot(self):
        """
        Optional method for plotting the recorded results.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Optional method for converting the recorded results to a dataframe.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep,
    potentially aggregated over time.

    By default, all living agents are included.
    Configurable to track only certain states (e.g. new infections, etc.).
    Updates are stored in a dedicated ss.Results object.

    Args:
        age_bins (array): bin edges for ages
        age_bin_labels (array/list): bin names
        to_record (dict): states to record (mapping from attribute name to dict of specs)
        record_from (float): start year
        record_until (float): end year
        aggregate_sex (bool): if True, sum over m/f
        aggregate_time (str): how to aggregate time samples; e.g. 'mean', 'sum', 'subsample'
        scaling (float): multiply all histogram counts by this value
        resampling_period (float): how often to record data in real time units
        name (str): label for this monitor
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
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
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Internal counters and placeholders
        self.ti = 0               # For indexing the "stock" or collection array
        self.monitor_step = None  # Number of sim timesteps that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None         # Number of timepoints we actually record
        self.nags = None          # Number of age groups
        self.yearvec = None       # Vector of times we record at
        self.record = None        # Function pointer for how to record data
        self.agg_func = None      # For aggregator
        self.sample = None        # Another function pointer for sampling
        self._apply = None        # Internal pointer for applying logic each step
        self.stock_ntpts = None   # Number of timesteps for the "stock" or intermediate array
        self.stocks = ss.Results(self.name)  # "stock" results; aggregated later

        return

    def init_pre(self, sim):
        """
        Called before the sim starts. Here we set up the internal storage,
        parse the user configuration, create the result arrays, etc.
        """
        super().init_pre(sim)

        self.set_observation_interval(sim)

        # Aggregation function
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in set(aggregation_functions):
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide if we are subsampling or aggregating
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # Internal storage uses each sim timestep in the observation window
            self.stock_ntpts = len(sc.inclusiverange(self.record_from,
                                                     self.record_until,
                                                     sim.pars.dt))

        # Age bins
        if self.age_bins is not None:
            self.nags = len(self.age_bins) - 1
            if self.age_bin_labels is None:
                self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
            self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
            self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        else:
            raise ValueError("Age bins must be provided for histograms_by_age_sex_monitor.")

        # States or attributes to record
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        # For each attribute, create a result array in self.stocks and self.results
        # We'll store the time-detailed data in self.stocks and aggregate it into
        # self.results in finalize()
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} because 'path' is missing from config.")

            # Decide label
            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            # We'll keep sex aggregated or separate
            if self.aggregate_sex:
                sexes = ["b"]  # aggregate both
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                # Stock array (time x agebins)
                self.stocks += [
                    ss.Result(name=f"{sex}_{attrlbl}",
                              module=self.name,
                              shape=(self.stock_ntpts, self.nags),
                              dtype=float,
                              scale=False,
                              label=f"{sex}_{reslbl}")
                ]
                # Final array to store aggregated results
                self.results += [
                    ss.Result(name=f"{sex}_{attrlbl}",
                              module=self.name,
                              shape=(self.ntpts, self.nags),
                              dtype=float,
                              scale=True,
                              label=f"{sex}_{reslbl}")
                ]

        # Also store the "yearvec" in the final results
        self.results += [
            ss.Result(name="yearvec",
                      module=self.name,
                      shape=(self.ntpts,),
                      dtype=float,
                      scale=False,
                      label="Calendar years (float representation)")
        ]

        # Configure how to record each step
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Decide which method to use for recording data based on whether or not we are
        aggregating sexes.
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
        Determine the actual start/end times of observation, ensuring they
        lie within the simulation start/end times.
        """
        start = self.record_from
        stop = self.record_until
        p = sim.pars
        if start is None and stop is None:
            start = p.start
            stop = p.stop
        elif start is not None and stop is None:
            start = max(start, p.start)
            stop = p.stop
        elif start is None and stop is not None:
            start = p.start
            stop = min(stop, p.stop)
        # else both are not None, do nothing special

        self.record_from = start
        self.record_until = stop
        return

    # ---- Step-based recorders ----
    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female/male data into self.stocks arrays at index self.ti
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated-both-sexes data into self.stocks array at index self.ti
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        The actual logic to figure out how many people are in each state,
        split by sex. Called once per "step."
        """
        ti = sim.ti
        living = sim.people.alive
        male = sim.people.male & living
        fem = sim.people.female & living

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            # If it's a "ti_" attribute, that means "newly became" this state at the time index == ti
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & fem).uids
                m_uids = ((vals == ti) & male).uids
            else:
                f_uids = (vals & fem).uids
                m_uids = (vals & male).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids],
                                                 bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids],
                                                 bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        If we are combining sexes, do it all in one histogram.
        """
        ti = sim.ti
        living = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living).uids
            else:
                b_uids = (vals & living).uids
            b_vals = self.scaling * np.histogram(sim.people.age[b_uids],
                                                 bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """
        Called if we are "subsampling" time, i.e. only record at certain intervals.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Called if we aggregate states over the entire time bin,
        then combine them at finalization.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Aggregate the raw "stock" data if an aggregator is provided.
        For example, if self.agg_func is np.mean, we break up the data
        in blocks of self.monitor_step timesteps, aggregate them,
        and produce fewer final timepoints.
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

    def step(self):
        """
        Called each timestep by the sim. If within the observation period,
        record data.
        """
        sim = self.sim
        if sim.year >= self.record_from and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize(self):
        """
        At simulation end, finalize the results. We copy from self.stocks
        into self.results, applying the aggregator if needed.
        """
        for stock_name, stock_res in self.stocks.items():
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(stock_res[:])
            else:
                self.results[stock_name][:] = stock_res[:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return

    def to_df(self):
        """
        Transform results to a pandas DataFrame (time x agebin x label).
        Each row = year, label, age_bin_lb, age_bin_ub, age_bin_label, x
        """
        # We'll read from "results" after finalize
        # (the aggregated data or the single sample data if aggregator wasn't used).
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            # We expect shape == (ntpts, nags)
            # We'll "unroll" over the 2D array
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
        Plot the final results as bar plots of each statistic by age bin,
        at selected time indices.

        Args:
            key (str): which results key to plot (optional)
            t_index (list/int): which time indices to plot; can be a single int or a list
            fig (matplotlib Figure): if provided, plot to this figure
            style (str): a valid style (e.g. "fancy")
            fig_kw (dict): passed to sc.getrowscols()
            plot_kw (dict): passed to ax.bar()
        """
        import matplotlib.pyplot as plt

        # Flatten results
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        # Basic figure config
        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'alpha': 0.2}, plot_kw)

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        yearvec = self.yearvec
        if t_index is None:
            if len(yearvec) < 2:
                t_index = [0]
            else:
                # pick up to 5 random time points if none specified
                t_index = np.random.choice(len(yearvec) - 1, 5, replace=False)

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes

            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (reskey, arr) in zip(axs, flat.items()):
                for tidx in sorted(sc.promotetolist(t_index)):
                    if tidx < len(arr):
                        ax.bar(np.arange(self.nags),
                               arr[tidx, :],
                               **plot_kw,
                               label=f"t={yearvec[tidx]:.4f}")
                        ax.set_xticks(np.arange(self.nags))
                        ax.set_xticklabels(self.age_bin_labels)
                title = getattr(arr, 'label', reskey)
                ax.set_title(title)
                ax.set_xlabel('Age bin')
                ax.legend()

            sc.figlayout(fig=fig)

        return fig

    def plot_waterfall(self, key=None, max_timepoints=16,
                       fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a stylized "waterfall" or "stacked" representation of the evolution
        of the distribution across time. Potentially quite specialized.

        Args:
            key (str): which results key to plot
            max_timepoints (int): maximum number of timepoints to plot
            fig (matplotlib Figure): optional existing figure
            style (str): plotting style
            fig_kw: figure kw
            plot_kw: bar or fill kwargs
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde  # optional dependency

        flat = self.results.flatten()
        flat.pop('yearvec', None)

        n_cols = np.ceil(np.sqrt(len(flat)))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec
        y_scaling = plot_kw['y_scaling']

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes

            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (reskey, arr) in zip(axs, flat.items()):
                for idx, ti in enumerate(t_indices):
                    if ti >= len(arr):
                        continue
                    data_ti = arr[ti, :]
                    # Attempt a rough kernel density estimate.
                    try:
                        sum_data_ti = data_ti.sum()
                        if sum_data_ti > 0:
                            # Weighted random sample from the age_bin_centers
                            # approximate distribution
                            probs = data_ti / sum_data_ti
                            resamples = np.random.choice(self.age_bin_centers,
                                                         size=self.nags * 100,
                                                         p=probs)
                            kde = gaussian_kde(resamples)
                            kde_data = kde(self.age_bin_centers)
                            kde_data = kde_data / kde_data.max() + y_scaling * idx
                            data_ti_rescaled = data_ti / data_ti.max()
                            ax.fill_between(self.age_bin_centers,
                                            y_scaling * idx,
                                            kde_data,
                                            color='#2f72de',
                                            alpha=0.3)
                            ax.bar(self.age_bin_centers,
                                   data_ti_rescaled,
                                   bottom=y_scaling * idx,
                                   color='#2f72de',
                                   alpha=0.3,
                                   edgecolor="white")
                            ax.plot(self.age_bin_centers, kde_data,
                                    color='black', alpha=0.7)
                    except:
                        pass

                # labeling
                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels(yearvec[t_indices])
                ax.set_ylabel('Year')
                title = getattr(arr, 'label', reskey)
                ax.set_title(title)

            sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    Example "monitor" that checks certain consistency conditions among disease states
    once per timestep. If they are ever violated, the run fails or raises an error.

    Used mainly for debugging or as a "sanity check" that states do not overlap.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self):
        """
        Called each timestep; checks that states that should be mutually exclusive
        and collectively exhaustive are consistent. If not, raises an error.
        """
        sim = self.sim
        if 'typhoid' not in sim.diseases:
            return

        typ = sim.diseases.typhoid

        # Check some sets of states
        # For example, mutually exclusive states
        all_any = typ.unexposed | typ.susceptible | typ.prepatent | typ.acute | typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
        if not all_any.all():
            raise ValueError('Some agents do not appear in any relevant disease state (not collectively exhaustive).')

        # e.g. susceptible & infected should not overlap
        if (typ.susceptible & typ.infected).any():
            raise ValueError('Some agents are marked both susceptible and infected (states not mutually exclusive).')

        # e.g. unexposed & infected should not overlap
        if (typ.unexposed & typ.infected).any():
            raise ValueError('Some agents are marked both unexposed and infected (states not mutually exclusive).')

        # Optional additional checks
        # e.g. symptomatic & asymptomatic
        if (typ.asymptomatic & typ.symptomatic).any():
            raise ValueError('Some agents are both asymptomatic and symptomatic (not mutually exclusive).')

        return

    def finalize(self):
        """
        No final calculations needed, but method is required for completeness.
        """
        super().finalize()
        return