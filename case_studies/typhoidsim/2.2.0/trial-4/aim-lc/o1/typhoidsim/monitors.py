"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes were previously derived from starsim's "Analyzer", but have
been updated here to inherit from starsim's "Module" to ensure compatibility
with the current starsim API.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (called "monitors" here)
and classes that can optionally take as input empirical data and perform
additional calculations (for example, for calibration or optimization).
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
    Base class for passive measurements / observation processes.

    Unlike Interventions, Monitors do not alter the state of the simulation,
    but simply record or analyze it at each time step.
    """

    def __init__(self, period=None, **kwargs):
        """
        Args:
            period (float): (Optional) The frequency in simulation time units at
                            which to measure/record data. Not used by default.
            kwargs (dict): Additional keyword arguments passed to the parent Module.
        """
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Initialization before the simulation starts running.

        Called automatically by the framework; do not call directly.
        """
        super().init_pre(sim)
        return

    def step(self):
        """
        The main method called automatically each simulation timestep.
        By default, this does nothing. Override in subclasses as needed.
        """
        return

    def finalize(self):
        """
        Called after the simulation has ended.

        Override in subclasses if final processing of recorded data is needed.
        """
        super().finalize()
        return

    def plot(self):
        """
        Create custom plots of recorded data. Override in subclasses.

        Raises:
            NotImplementedError: if not overridden in a subclass.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Export recorded data to a Pandas dataframe. Override in subclasses.

        Raises:
            NotImplementedError: if not overridden in a subclass.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records and aggregates counts by age and sex on each timestep.

    By default, it records a set of typhoid-related states from the Typhoid
    disease module, plus the "alive" state from the People object.

    Scaling is a factor to adjust counts to account for imperfect sampling,
    e.g. health-seeking behavior or diagnostic sensitivity.

    Example usage:
        monitor = histograms_by_age_sex_monitor(
            age_bins=[0, 5, 15, 25, 65, 100],
            record_from=2020, record_until=2050,
            aggregate_sex=False,
            aggregate_time=None,
            scaling=0.45,
        )
        sim = ss.Sim(diseases="typhoid", analyzers=monitor)
        sim.run()
        df = monitor.to_df()
        monitor.plot()
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None, name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Binning params
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels  # If not provided, will be auto-generated
        self.age_bin_centers = None          # Midpoints of each bin
        self.age_bin_lbl_to_idx = None       # Mapping from bin-label to index

        # Recording definitions
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Step counters and shapes
        self.ti = 0
        self.monitor_step = None   # integer number of dt's per resampling
        self.monitor_period = None # actual time (e.g. years) per resampling
        self.ntpts = None          # final number of timepoints we store
        self.nags = None           # number of age groups
        self.yearvec = None        # discrete times at which we record

        # For storing raw results prior to final aggregation
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)

        # For storing final results in the standard place
        self.agg_func = None
        self.sample = None
        self._apply = None

        return

    def init_pre(self, sim):
        """
        Initialization before simulation starts running.

        Called automatically by the framework; do not call directly.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Time aggregation methods
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions[self.aggregate_time]
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.pars.dt

        # Build a vector of times (e.g. years) at which to record
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # Decide how many timepoints to store
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            # We'll gather internal "stock" data every dt, then aggregate
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(
                sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt)
            )

        # Set up binning
        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Which attributes to record
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected",
                "ti_prepatent", "prepatent",
                "ti_acute", "acute",
                "ti_subclinical", "subclinical",
                "ti_chronic", "chronic",
                "ti_recovered", "recovered",
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        # Create placeholders for data
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                err = (
                    f"Cannot record '{attrname}' from `to_record` because 'path' is missing. "
                    f"See docs for usage."
                )
                raise ValueError(err)
            # Make a descriptive label for the result
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)

            # Infer dtype if relevant
            res_dtype = specs.get("dtype", float)

            self.attrname_to_stockname[attrname] = attrlbl

            # Sex dimension
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            for sex in sexes:
                self.stocks += [
                    ss.Result(
                        name=self.name,
                        label=f"{sex}_{reslbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                    )
                ]
                self.results += [
                    ss.Result(
                        name=f"{sex}_{reslbl}",
                        label=f"{sex}_{reslbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                    )
                ]

        # Yearvec is included so that we can see at which times the data is stored
        self.results += [
            ss.Result(name="yearvec", label="Calendar years", shape=(self.ntpts,), dtype=float, scale=False)
        ]

        # Configure our methods for data collection
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Decide how to handle separate vs. aggregated sexes.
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
        Clip the user's specified record_from and record_until to the sim's time range,
        if needed, or use defaults if not provided.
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
        Save female and male values.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Save aggregated (both) values.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Collect data from the specified module attributes,
        split by female vs. male.
        """
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            # "ti_xxx" means "time of xxx"
            if attrname.startswith("ti_"):
                f_uids = ((vals == ti) & living_femal).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                f_uids = (vals & living_femal).uids
                m_uids = (vals & living_males).uids

            f_vals = self.scaling * np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Collect data from the specified specs, with no sex split.
        """
        ti = sim.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids

            b_vals = self.scaling * np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """
        If not aggregating over time, record only at the relevant steps,
        i.e. matching the yearvec.
        """
        # If we are exactly on a sampling step
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        If aggregating over time, gather data at every dt, then combine
        them at finalize().
        """
        self._apply(sim)
        self.ti += 1
        return

    def apply(self, sim):
        """
        Called each timestep (via self.step() -> self.apply(sim)) to collect data
        if we are within the observation window.
        """
        if sim.year >= self.record_from and sim.year <= self.record_until:
            self.sample(sim)
        return

    def step(self):
        """
        Called by the simulation each timestep. Delegates to self.apply().
        """
        self.apply(self.sim)
        return

    def aggregate(self, vals):
        """
        If an aggregation function is requested, apply it to the "stock" data
        and downsample to the final number of timepoints (self.ntpts).
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, int(self.monitor_step), self.nags)

        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def finalize(self):
        """
        Final step after the simulation ends: finalize the recorded results,
        including time aggregation and storing yearvec.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                aggregated_values = self.aggregate(self.stocks[stock_name][:])
                self.results[stock_name][:] = aggregated_values
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]

        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return

    def to_df(self):
        """
        Convert the final data to a Pandas dataframe with columns:
            label, x, age_bin_lb, age_bin_ub, age_bin_label, year
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],
                    "age_bin_ub": self.age_bins[ab_idx + 1],
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.results["yearvec"][:],
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot final results as bar plots for selected time points.

        Args:
            key (str): If provided, only plot those result keys (substrings).
            t_index (list or int): Which time indices to plot. By default pick 5 random points.
            fig (Figure): If provided, add subplots here. Otherwise create a new figure.
            style (str): Matplotlib style.
            fig_kw (dict): Passed to plt.subplots().
            plot_kw (dict): Passed to ax.bar().
        """
        import matplotlib.pyplot as plt

        # Prepare data
        flat = self.results.flatten()
        flat.pop('yearvec', None)
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'alpha': 0.2}, plot_kw)

        yearvec = self.results["yearvec"][:]
        if t_index is None:
            t_index = np.random.choice(len(yearvec) - 1, min(5, len(yearvec) - 1), replace=False)

        if key is not None:
            flat = {k: v for k, v in flat.items() if (key in k.lower())}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes

            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res_val) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    barvals = res_val[tidx, :]
                    ax.bar(np.arange(len(self.age_bin_centers)), barvals,
                           label=f"t={yearvec[tidx]:.4f}", **plot_kw)
                    ax.set_xticks(np.arange(len(self.age_bin_centers)))
                    ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(res_key)
                ax.set_xlabel('Age (years)')
                ax.legend()

            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Create a waterfall plot, stacking histograms over time.

        Args:
            key (str): If provided, only plot those result keys (substrings).
            max_timepoints (int): Maximum timepoints to show.
            fig (Figure): If provided, add subplots here. Otherwise create a new figure.
            style (str): Matplotlib style.
            fig_kw (dict): Passed to plt.subplots().
            plot_kw (dict): Additional plot args, e.g. y_scaling.

        Returns:
            figure: The matplotlib figure.
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop('yearvec', None)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2, 'y_scaling': 0.9}, plot_kw)
        y_scaling = plot_kw.pop('y_scaling')

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints

        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)
        yearvec = self.results["yearvec"][:]

        if key is not None:
            flat = {k: v for k, v in flat.items() if (key.lower() in k.lower())}

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_key, res_val) in zip(axs, flat.items()):
                # Waterfall along vertical axis: each timepoint is offset
                for idx, ti in enumerate(t_indices):
                    data_ti = res_val[ti, :]
                    try:
                        # Weighted random sample from bins, based on counts
                        s = data_ti.sum()
                        if s == 0:
                            # If there's no data for that time, skip
                            continue

                        sample_probs = data_ti / s
                        resamples = np.random.choice(
                            self.age_bin_centers, size=self.nags * 100, p=sample_probs
                        )
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx

                        # Scale these bars to 1 and offset them
                        data_ti_norm = data_ti / (data_ti.max() if data_ti.max() else 1.0)
                        data_ti_norm = data_ti_norm + y_scaling * idx

                        ax.fill_between(self.age_bin_centers, y_scaling * idx, kde_data,
                                        color='#2f72de', alpha=0.3)
                        ax.bar(self.age_bin_centers, data_ti_norm - y_scaling * idx,
                               bottom=y_scaling * idx, width=1.0, color='#2f72de',
                               alpha=0.3, edgecolor="white")
                        ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                    except Exception:
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                # time axis is vertical
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[ii]:.2f}" for ii in t_indices])
                ax.set_ylabel('Time index → year')
                ax.set_title(res_key)

            sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A simple "check" monitor that runs after each simulation step, verifying that
    certain Typhoid disease states are mutually exclusive or collectively exhaustive.

    Intended primarily for debugging or ensuring that assumptions remain valid.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self):
        """
        Called automatically each timestep; check states if the Typhoid disease is present.
        """
        self.apply(self.sim)
        return

    def apply(self, sim):
        """
        Perform the actual checks on the disease states.
        """
        # Access the Typhoid module
        if 'typhoid' not in sim.diseases:
            return  # If the sim does not have Typhoid, skip

        typ = sim.diseases.typhoid

        # Check mutual exclusivity
        # Example: "unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered"
        mut_exc_1 = not (typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                         typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = not (typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = not (typ.susceptible & typ.infected).any()
        mut_exc_4 = not (typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError("States intended to be mutually exclusive appear to overlap (set 1).")

        if not mut_exc_2:
            raise ValueError("States Symptomatic and Asymptomatic appear to overlap (set 2).")

        if not mut_exc_3:
            raise ValueError("States Susceptible and Infected appear to overlap (set 3).")

        if not mut_exc_4:
            raise ValueError("States Unexposed and Infected appear to overlap (set 4).")

        # Check that they're collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError("States do not appear collectively exhaustive.")

        self.success = True
        return

    def finalize(self):
        """
        After the simulation ends, we could check final states or summarize.
        """
        super().finalize()
        return