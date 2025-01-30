"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes inherit from starsim's Module, but function as passive observers
(monitors), rather than active controllers (interventions).

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors), and classes
that can optionally take empirical data and perform additional calculations
as part of a workflow.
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
    Base class for passive measurement / observation processes.

    In the new Starsim API, we inherit from ss.Module so that these
    classes are run automatically each timestep (via step()).
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """Called once before the start of the simulation."""
        super().init_pre(sim)
        return

    def step(self):
        """
        If needed, define any per-timestep logic for the monitor here.
        By default, does nothing.
        """
        return

    def finalize(self):
        """Called once after the simulation completes."""
        super().finalize()
        return

    def plot(self):
        """Placeholder for child classes to override if needed."""
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """Placeholder for child classes to override if needed."""
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, records a set of states (e.g. infected, prepatent, etc.)
    in age bins, split by sex. The user can provide a different set of
    states and how to locate them in sim modules via the "to_record"
    argument.

    Optionally aggregates in time, e.g. daily → weekly.

    scaling is a factor used to scale the observed counts, e.g. to model
    imperfect detection or partial reporting. By default, scaling=1.0.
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

        self.ti = 0  # Will track the index into the "stock" arrays

        # Will be set during init_pre():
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
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        """Initialize and set up data structures just before the sim starts."""
        super().init_pre(sim)
        self.set_observation_interval(sim)

        # Pick an aggregation function, if desired
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period/sim.pars.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.pars.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            # For the "stock" arrays, we store at the sim's dt resolution
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.pars.dt))

        self.nags = len(self.age_bins) - 1  # Number of age groups

        # If not provided, create suitable labels for the user
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[0:-1] + self.age_bins[1:])/2.0

        # States to record
        if self.to_record is None:
            states_of_interest = [
                "ti_infected", "infected", "ti_prepatent", "prepatent",
                "ti_acute", "acute", "ti_subclinical", "subclinical",
                "ti_chronic", "chronic", "ti_recovered", "recovered"
            ]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            # Also record "alive" from the people object
            self.to_record["alive"] = dict(path=("people",))

        # Build up the internal results storages
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(
                    f"Cannot record '{attrname}' because 'path' is missing from the `to_record` config."
                )

            # If needed, user can override dtype in specs
            if "dtype" in specs:
                res_dtype = specs["dtype"]
            else:
                res_dtype = float

            if attrname.startswith("ti_"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"

            reslbl = specs["label"] if "label" in specs else attrlbl
            self.attrname_to_stockname[attrname] = attrlbl

            # If aggregating sex
            sexes = ["b"] if self.aggregate_sex else ["f", "m"]

            for sex in sexes:
                self.stocks += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        shape=(self.stock_ntpts, self.nags),
                        dtype=res_dtype,
                        scale=False,
                        label=f"{sex}_{reslbl}",
                    )
                ]
                self.results += [
                    ss.Result(
                        self.name,
                        f"{sex}_{attrlbl}",
                        shape=(self.ntpts, self.nags),
                        dtype=res_dtype,
                        scale=True,
                        label=f"{sex}_{reslbl}",
                    )
                ]

        # One final result for the time vector
        self.results += [
            ss.Result(
                self.name,
                "yearvec",
                shape=(self.ntpts,),
                dtype=float,
                scale=False,
                label="Calendar years (float representation)",
            )
        ]

        # Decide which function does the sampling each timestep
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """Select the appropriate recording function, depending on whether we separate sexes or not."""
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Adjust the user-supplied record_from / record_until so that
        they're within the simulation start/end, if not given or out of range.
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
        self.record_from, self.record_until = start_year, stop_year
        return

    # ----- Recording functions

    def _record_fm(self, f_vals, m_vals, stock_name):
        """Record separate female/male values for this time index."""
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """Record aggregated (both sexes) values for this time index."""
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """Compute histograms for each sex separately."""
        ti = sim.ti
        living_folks = sim.people.alive
        living_males = sim.people.male & living_folks
        living_femal = sim.people.female & living_folks

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)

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
        """Compute histograms aggregated across both sexes."""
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

    # ----- Sampling modes

    def _default_sampling(self, sim):
        """
        Record only at the chosen interval (monitor_step) – if the user
        sets, e.g. monitor_step=10, record every 10 timesteps.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Collect data at every step, then aggregate at the end (in finalize).
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Applies the chosen aggregation function (mean, sum, etc.) along
        the time axis, to reduce from stock_ntpts → ntpts in shape.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[: self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                # If it aligns well, return
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    # ----- The main hooking points for the simulation

    def step(self):
        """
        Called each simulation timestep. Decides whether or not to record data
        depending on user-specified aggregation modes.
        """
        sim = self.sim
        if sim.year >= self.record_from and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize(self):
        """
        Called once after the simulation completes. Aggregates the stored data
        (if needed), then writes it to self.results.
        """
        for stock_name in self.stocks:
            stockvals = self.stocks[stock_name][:]
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(stockvals)
            else:
                self.results[stock_name][:] = stockvals
        self.results["yearvec"][:] = self.yearvec

        super().finalize()
        return

    # ----- User helper methods for exporting or plotting

    def to_df(self):
        """
        Transform results into a pandas DataFrame.

        Each row is (time, age_bin, result_label).
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            # res_value has shape (ntpts, nags)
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
        Plot all histograms from the monitor at certain points in time.

        Args:
            key (str): if provided, only plot results whose names start with this key
            t_index (list or int): which time indices to plot
            fig (Figure): optional existing Matplotlib figure
            style (str): plotting style
            fig_kw (dict): figure creation parameters
            plot_kw (dict): bar-plot style parameters
        """
        flat = self.results.flatten()
        # Remove yearvec
        flat.pop("yearvec", None)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = float(np.clip((n_cols - 3) / 6 + 1, 1, 1.5))
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "alpha": 0.2}, plot_kw)

        yearvec = self.yearvec

        if t_index is None:
            # pick up to 5 random time points
            if len(yearvec) > 2:
                t_index = np.random.choice(len(yearvec) - 1, 5, replace=False)
            else:
                t_index = range(len(yearvec))

        with sc.options.with_style(style):
            if key is not None:
                # Filter out results that don't match key
                flat = {k: v for k, v in flat.items() if k.startswith(key)}

            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), make=True, ncols=None, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                # arr has shape (ntpts, nags)
                for tidx in sorted(t_index):
                    if tidx < arr.shape[0]:
                        ax.bar(
                            np.arange(self.nags),
                            arr[tidx, :],
                            **plot_kw,
                            label=f"t={yearvec[tidx]:0.2f}",
                        )
                ax.set_xticks(np.arange(self.nags))
                ax.set_xticklabels(self.age_bin_labels)
                ax.set_xlabel("Age (years)")
                ax.set_title(res_name)
                ax.legend()

        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Makes a waterfall plot, showing how the distribution evolves over time.

        For each time step, draws a "density" above the axis. This can help see
        how the distribution changes as time progresses.

        Note: uses a 1D kernel density approximation on bin centers.
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop("yearvec", None)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = float(np.clip((n_cols - 3) / 6 + 1, 1, 1.5))
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({"figsize": figsize}, fig_kw)
        plot_kw = sc.mergedicts({"lw": 2, "y_scaling": 0.9}, plot_kw)
        y_scaling = plot_kw["y_scaling"]

        if self.ntpts < max_timepoints:
            ntpts = self.ntpts
        else:
            ntpts = max_timepoints
        t_indices = np.linspace(0, self.ntpts - 1, ntpts, dtype=int)

        yearvec = self.yearvec

        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if k.startswith(key)}

            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (res_name, arr) in zip(axs, flat.items()):
                # For each time index in t_indices, build a kernel from the distribution
                for idx, ti in enumerate(t_indices):
                    if ti >= arr.shape[0]:
                        continue

                    data_ti = arr[ti, :]
                    if data_ti.sum() <= 0:
                        continue

                    try:
                        # Weighted random sampling from age_bin_centers
                        probs = data_ti / data_ti.sum()
                        resamples = np.random.choice(self.age_bin_centers, size=self.nags * 100, p=probs)
                        kde = gaussian_kde(resamples)
                        kde_data = kde(self.age_bin_centers)
                        kde_data = kde_data / kde_data.max() + y_scaling * idx

                        # normalized to top at 1.0
                        data_ti_norm = data_ti / data_ti.max() if data_ti.max() else data_ti

                        ax.fill_between(
                            self.age_bin_centers,
                            y_scaling * idx,
                            kde_data,
                            color="#2f72de",
                            alpha=0.3,
                        )
                        ax.bar(
                            self.age_bin_centers,
                            data_ti_norm,
                            bottom=y_scaling * idx,
                            color="#2f72de",
                            alpha=0.3,
                            edgecolor="white",
                        )
                        ax.plot(
                            self.age_bin_centers, kde_data, color="black", alpha=0.7
                        )
                    except:  # fallback
                        pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel("Age (years)")
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[ti]:0.2f}" for ti in t_indices])
                ax.set_ylabel("Time")
                ax.set_title(res_name)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    A trivial monitor that checks states for consistency each timestep (e.g., that
    certain Booleans are mutually exclusive, or that they're collectively exhaustive).

    Example usage: use for debugging or QA tests of a new disease model.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "states_consistency"
        self.success = True
        return

    def step(self):
        """
        Per-timestep check that certain states do not overlap.
        Raises an exception if consistency fails, otherwise sets self.success to True.
        """
        sim = self.sim

        # Quick example: retrieve 'typhoid' from self.sim.diseases
        typ = sim.diseases.typhoid

        # -- Examples of "mutually exclusive" states: these should not overlap
        mut_exc_1 = ~(
            typ.unexposed
            & typ.susceptible
            & typ.prepatent
            & typ.acute
            & typ.subclinical
            & typ.chronic
            & typ.recovered
        ).any()

        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError(
                "Individual Boolean states should be mutually exclusive but are not."
            )
        if not mut_exc_2:
            raise ValueError(
                "States Symptomatic and Asymptomatic should be mutually exclusive but are not."
            )
        if not mut_exc_3:
            raise ValueError(
                "States Susceptible and Infected should be mutually exclusive but are not."
            )
        if not mut_exc_4:
            raise ValueError(
                "States Immune and Infected should be mutually exclusive but are not."
            )

        # -- Example of "collectively exhaustive"
        coll_exh = (
            typ.unexposed
            | typ.susceptible
            | typ.prepatent
            | typ.acute
            | typ.subclinical
            | typ.chronic
            | typ.recovered
            | sim.people.dead
        ).all()

        if not coll_exh:
            raise ValueError(
                "Boolean states should be collectively exhaustive but are not."
            )

        # Set a boolean on self if we pass
        self.success = True
        return

    def plot(self):
        """
        This monitor has no meaning to plot. If you wanted, you could
        record the times it raised exceptions, etc. For now, we skip it.
        """
        raise NotImplementedError("This monitor does not produce plots.")

    def to_df(self):
        """
        This monitor does not produce any data table. 
        Simply raise an exception if called.
        """
        raise NotImplementedError("This monitor does not store data.")
