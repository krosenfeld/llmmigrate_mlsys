"""
Define "passive" observation modules (called "monitors" here) that do not
directly interfere with the course of a disease or with a simulation.

These classes are derived from starsim's ss.Module to ensure they are
executed in the correct part of the simulation workflow, and also to
make use of standard module methods (init, step, finalize, etc.).
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


###############################################################################
# Base class for passive measurement modules
###############################################################################

class Monitor(ss.Module):
    """
    Base class for passive measurements / observation modules.

    These modules observe or record information about the simulation without
    changing its course. Since each monitor is a Starsim module, it follows
    the init_pre(), step(), and finalize() workflow.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """If needed, perform initialization before the simulation starts."""
        super().init_pre(sim)
        return

    def step(self):
        """
        Called at each timestep. By default does nothing unless overridden.
        """
        return

    def finalize(self):
        """
        Called at the end of the simulation. By default does nothing.
        """
        super().finalize()
        return

    def plot(self):
        """
        Optional method to produce one or more plots, if relevant for this monitor.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Optional method to produce a dataframe of results from this monitor.
        """
        raise NotImplementedError(tyd.sorry_mssg)


###############################################################################
# Histograms by age and sex
###############################################################################

class histograms_by_age_sex_monitor(Monitor):
    """
    Records counts (or other statistics) of people by age and sex for each
    timestep over a specified range of time.

    Arguments:
        age_bins         (array): Edges of the histogram bins for age.
        age_bin_labels   (list): Labels for those bins; if None, auto-generate.
        to_record        (dict): Which attributes or states to record.
        record_from      (float): Start time (in simulation years) of recording.
        record_until     (float): End time (in simulation years) of recording.
        aggregate_sex    (bool): If True, all sexes are combined into a single bin.
        aggregate_time   (str): If None or "subsample", record each step where period applies; if "mean", "min", "max", etc., the data for that interval are aggregated.
        scaling          (float): Scale factor to apply to counts, e.g. to account for under-surveillance; default 1.0.
        resampling_period(float): The time interval for downsampling or aggregating.
        name             (str): Name for this monitor.

    By default, if to_record is None, this will monitor standard typhoid states
    (ti_infected, infected, etc.) plus 'alive'.

    Because it is a module, the sequence of calls is:
      - init_pre(sim): sets up arrays
      - step():        records data if within the record_from/record_until bounds
      - finalize():    aggregates data if needed, stores final results in self.results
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
        name=None
    ):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Bin definitions
        self.age_bins         = sc.promotetoarray(age_bins)
        self.age_bin_labels   = age_bin_labels
        self.age_bin_centers  = None
        self.age_bin_lbl_to_idx = None

        # Recording specifics
        self.to_record        = to_record
        self.record_from      = record_from
        self.record_until     = record_until
        self.scaling          = scaling
        self.aggregate_sex    = aggregate_sex
        self.aggregate_time   = aggregate_time
        self.resampling_period = resampling_period

        # Book-keeping
        self.ti               = 0
        self.monitor_step     = None  # integer # of timesteps to aggregate over
        self.monitor_period   = None  # real (year-based) period
        self.ntpts            = None  # number of final timepoints
        self.nags             = None  # number of age groups
        self.yearvec          = None  # array of final times
        self.agg_func         = None
        self.sample           = None
        self._apply           = None

        # Data placeholders
        self.stock_ntpts      = None
        self.stocks           = ss.Results(self.name)  # intermediate storage
        return

    ###########################################################################
    # Standard module flow
    ###########################################################################

    def init_pre(self, sim):
        """
        Set up everything needed for recording before simulation starts.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Map aggregator string -> function
        aggregation_functions = {
            "mean": np.mean,
            "min":  np.min,
            "max":  np.max,
            "median": np.median,
            "sum":  np.sum,
            "subsample": None
        }

        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period/sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            # e.g., no aggregation, or unknown aggregator, so just record each step
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt

        # The final time vector used in the aggregated results
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # If no aggregator, we effectively "subsample" each step
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)

        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # For internal "stock" arrays, we store every dt
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        # Age bins
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = 0.5*(self.age_bins[:-1] + self.age_bins[1:])

        # If to_record not supplied, record typical typhoid states + 'alive'
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected", "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic", "ti_recovered", "recovered"
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            self.to_record.update(dict(alive=dict(path=("people", ))))

        # Create data containers in self.stocks (intermediate) and self.results (final)
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                err = f"Cannot record [{attrname}] because 'path' is missing in the config dictionary."
                raise ValueError(err)

            # Type/dtype for results
            # In practice, everything is stored as floats internally
            # since we do histograms. If needed, can customize.
            res_dtype = specs["path"] if "dtype" in specs else float

            if attrname.startswith("ti"):
                # This is a newly triggered event in this timestep
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            # Decide how to store by sex
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            # Create intermediate store arrays ("stocks") and final result arrays
            for sex in sexes:
                self.stocks += ss.Result(
                    name=f"{sex}_{attrlbl}",
                    shape=(self.stock_ntpts, self.nags),
                    auto_plot=False,
                    label=f"{sex}_{reslbl}",
                    scale=False,  # we do not want starSim's population scaling here
                    dtype=res_dtype,
                )
                self.results += ss.Result(
                    name=f"{sex}_{attrlbl}",
                    shape=(self.ntpts, self.nags),
                    label=f"{sex}_{reslbl}",
                    dtype=res_dtype,
                    scale=True,  # after simulation, we might scale to pop
                    auto_plot=False,
                )

        # Also store a "yearvec" in the final results array
        self.results += ss.Result(
            name=f"yearvec",
            shape=(self.ntpts,),
            dtype=float,
            scale=False,
            auto_plot=False,
            label=f"Calendar time (years)",
        )

        # Configure how to record (sex-aggregated or not)
        self.configure_recording_functions()
        return

    def step(self):
        """
        Called each time step. Checks if we're within the recording interval
        (record_from <= sim.year <= record_until). If so, sample or aggregate data.
        """
        if (self.sim.year >= self.record_from) and (self.sim.year <= self.record_until):
            self.sample(self.sim)
        return

    def finalize(self):
        """
        At the end of the simulation, aggregate data if needed, then fill
        the final results arrays.
        """
        # Perform the actual data aggregation
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        # Store the yearvec
        self.results["yearvec"][:] = self.yearvec

        # By calling super().finalize(), we maintain standard finalization logic
        super().finalize()
        return

    ###########################################################################
    # Helper methods
    ###########################################################################

    def configure_recording_functions(self):
        """
        Decide whether we store female+male counts separately or aggregated.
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
        Set record_from and record_until if None, ensuring they do not exceed
        sim start or sim end. If user-supplied bounds are out of range, clamp them.
        """
        if (self.record_from is None) and (self.record_until is None):
            start_year = sim.pars.start
            stop_year = sim.pars.stop
        elif (self.record_from is not None) and (self.record_until is None):
            start_year = max(self.record_from, sim.pars.start)
            stop_year  = sim.pars.stop
        elif (self.record_from is None) and (self.record_until is not None):
            start_year = sim.pars.start
            stop_year  = min(self.record_until, sim.pars.stop)
        else:
            start_year = self.record_from
            stop_year  = self.record_until

        self.record_from = start_year
        self.record_until = stop_year
        return

    ###########################################################################
    # Data recording
    ###########################################################################

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female & male values separately in the "stocks" arrays.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values in the "stocks" arrays.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        For each of the to_record states, separate female vs male, and bin by age.
        """
        ti = sim.ti
        alive = sim.people.alive
        living_males = sim.people.male & alive
        living_femal = sim.people.female & alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

            # If this attribute is a "time triggered" state, e.g. "ti_infected", we record
            # who has it triggered exactly this timestep
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_femal).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_femal).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling*np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling*np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        For each to_record state, combine both sexes, bin by age.
        """
        ti = sim.ti
        alive = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & alive).uids
            else:
                b_uids = (vals & alive).uids

            b_vals = self.scaling*np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    ###########################################################################
    # Step sampling
    ###########################################################################

    def _default_sampling(self, sim):
        """
        If no aggregator, record each time sim.ti is a multiple of monitor_step
        (usually monitor_step=1, so record each step).
        """
        if (sim.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        If aggregator is used (sum, mean, etc.), we always accumulate data,
        and do the final aggregator calculation in finalize().
        """
        self._apply(sim)
        self.ti += 1
        return

    ###########################################################################
    # Final aggregator
    ###########################################################################

    def aggregate(self, vals):
        """
        Using self.agg_func, compress the stock array from "stock_ntpts" to "ntpts".
        """
        if self.aggregate_time is None:
            return vals

        remainder = (self.stock_ntpts % self.monitor_step)
        reshaped = vals[:(self.stock_ntpts - remainder)].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            # main chunk
            down_main = self.agg_func(reshaped, axis=1)
            if down_main.shape[0] == self.ntpts:
                return down_main
            # leftover chunk
            leftover_chunk = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([down_main, leftover_chunk[None, :]])
        else:
            return self.agg_func(reshaped, axis=1)

    ###########################################################################
    # Exports and plotting
    ###########################################################################

    def to_df(self):
        """
        Convert final results to a dataframe suitable for analysis.
        """
        dfs = []
        for res_name, arr in self.results.items():
            if res_name == "yearvec":
                continue
            # We expect shape = (ntpts, nags)
            n_time = arr.shape[0]
            n_ageg = arr.shape[1]
            for age_idx in range(n_ageg):
                data = {
                    "label":        res_name,
                    "x":            arr[:, age_idx],
                    "age_bin_lb":   self.age_bins[age_idx],
                    "age_bin_ub":   self.age_bins[age_idx + 1],
                    "age_bin_label":self.age_bin_labels[age_idx],
                    "year":         self.results["yearvec"][...],  # the stored yearvec
                }
                dfs.append(pd.DataFrame(data))

        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot bar charts of each result at a selection of time points.
        If t_index is None, picks some random time points to illustrate.

        Args:
            key (str): if supplied, only plot results whose name starts with this string
            t_index (int/list): which time indices to plot
        """
        import matplotlib.pyplot as plt

        # Flatten the results
        flat = self.results.flatten()
        flat.pop('yearvec', None)  # Remove the yearvec from the main dictionary
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor

        fig_kw  = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)

        yearvec = self.results["yearvec"][...]
        if t_index is None:
            # pick a few random time points
            if len(yearvec) > 2:
                t_index = np.random.choice(len(yearvec) - 1, size=5, replace=False)
            else:
                t_index = range(len(yearvec))

        # Filter by key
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
                for ti in sorted(t_index):
                    # bar plot across age bins for each selected year
                    ax.bar(
                        np.arange(len(self.age_bin_labels)),
                        res[ti, :],
                        **plot_kw,
                        label=f"t={yearvec[ti]:.2f}",
                        alpha=0.3
                    )
                    ax.set_xticks(np.arange(len(self.age_bin_labels)))
                    ax.set_xticklabels(self.age_bin_labels, rotation=45, ha='right')
                title = getattr(res, 'label', k)
                ax.set_title(title)
                ax.set_xlabel('Age bin')
                ax.legend()
            sc.figlayout(fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a "waterfall" style view, stacking multiple time slices,
        typically used for advanced visualization.
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop('yearvec', None)
        n_cols = 1  # Typically just put everything in one row for simpler plotting
        default_figsize = np.array([10, 6])
        fig_kw  = sc.mergedicts({'figsize': default_figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)

        if key is not None:
            flat = {k: v for k, v in flat.items() if k.startswith(key)}

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)
        yearvec = self.results["yearvec"][...]
        y_scaling = plot_kw['y_scaling']

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                # Waterfall across time
                for di, time_idx in enumerate(t_indices):
                    data_t = arr[time_idx, :]
                    # Attempt a "density" look by resampling
                    try:
                        if data_t.sum() <= 0:
                            # If there's no data or sum=0, skip
                            continue
                        # Weighted random choice of age bins
                        pvals = data_t / data_t.sum()
                        reps  = np.random.choice(self.age_bin_centers, size=self.nags * 100, p=pvals)
                        kde   = gaussian_kde(reps)
                        kde_vals = kde(self.age_bin_centers)
                        kde_vals = kde_vals / kde_vals.max() + y_scaling * di

                        # Also scale the bar up to 1, then place it at y_scaling*di
                        data_t_normed = data_t / data_t.max()
                        offset = y_scaling * di

                        ax.fill_between(
                            self.age_bin_centers, offset, kde_vals, color='#2f72de', alpha=0.3
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_t_normed,
                            bottom=offset,
                            color='#2f72de',
                            alpha=0.3,
                            edgecolor="white"
                        )
                        ax.plot(self.age_bin_centers, kde_vals, color='black', alpha=0.7)

                    except Exception:
                        pass

                ax.set_xlim(self.age_bins[0], self.age_bins[-1])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling*np.arange(len(t_indices)))
                ax.set_yticklabels([f'{yearvec[ii]:.2f}' for ii in t_indices])
                ax.set_ylabel('Time index (year)')

                title = getattr(arr, 'label', res_name)
                ax.set_title(title)
            sc.figlayout(fig)
        return fig


###############################################################################
# Monitor that checks if states are consistent
###############################################################################

class states_consistency_monitor(Monitor):
    """
    Simple example of a monitor used for debugging. Checks or asserts that
    some states are mutually exclusive or collectively exhaustive.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self):
        """
        Called each timestep. We'll check consistency here or after each step,
        but in practice you might want to check only once, or infrequently.
        """
        if self.sim is not None:
            self.apply(self.sim)
        return

    def apply(self, sim):
        """
        Logic that checks for contradictory states, etc.
        Raises ValueError if something is inconsistent.
        """
        # This references a specific disease (typhoid) in the sim
        if 'typhoid' not in sim.diseases:
            return  # Not present, skip checking

        typ = sim.diseases.typhoid

        # Check some exclusive states
        # 1) multiple boolean states for same agent
        mut_exc_1 = ~(
            typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
            typ.subclinical & typ.chronic & typ.recovered
        ).any()
        # 2) symptomatic vs asymptomatic
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        # 3) susceptible vs infected
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        # 4) unexposed vs infected
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('Typhoid states are not mutually exclusive #1')
        if not mut_exc_2:
            raise ValueError('Typhoid states are not mutually exclusive #2')
        if not mut_exc_3:
            raise ValueError('Typhoid states are not mutually exclusive #3')
        if not mut_exc_4:
            raise ValueError('Typhoid states are not mutually exclusive #4')

        # Check collectively exhaustive except for dead
        coll_exh = (
            typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
            typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError('Typhoid states are not collectively exhaustive')

        # If we get here, all checks out
        self.success = True
        return

    def finalize(self):
        """
        Called at the end of the simulation. Could do extra logging if needed.
        """
        super().finalize()
        return
