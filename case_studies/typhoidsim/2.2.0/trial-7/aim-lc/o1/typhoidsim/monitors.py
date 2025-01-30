"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are conceptually similar to analyzers: they “observe” or
“monitor” data in the simulation. They do not alter the simulation flow
themselves, but they can record or check consistency of states.

This module exists to emphasize a functional distinction between classes
that only subsample and/or aggregate simulated data (monitors) vs. classes
that can optionally take as input empirical data and perform additional
calculations or be used as "steps" in an optimization process.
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
    Base class for passive measurement/observation processes.

    By default, step() calls self.apply(self.sim) so that child classes
    may implement all operational logic in apply(sim).

    Args:
        period (float): Optional field indicating a sampling or update period.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Runs before the simulation is fully initialized. Typically, child classes
        override this method to set up data structures.
        """
        super().init_pre(sim)
        return

    def step(self):
        """
        Called at every timestep from the simulation; by default calls .apply().
        Child classes can override this if needed.
        """
        self.apply(self.sim)
        return

    def apply(self, sim):
        """
        Perform primary monitoring logic. Child classes should override this.
        """
        pass

    def finalize(self):
        """
        Called at the end of the simulation run. Child classes can override.
        """
        super().finalize()
        return

    def plot(self):
        """
        By default, not implemented. Child classes can override.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        By default, not implemented. Child classes can override to export data.
        """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    By default, it aggregates or samples these counts and stores them
    in internal arrays (stocks) which are then aggregated or
    resampled at the end if requested (e.g. daily stored but monthly reported).

    scaling: A factor to scale the counts for imperfect sampling/testing.
    For instance, if only 60% of cases are detected, you might specify scale=1/0.6.

    aggregate_sex: If True, a single dimension for sex is used ('b' for both).
    Otherwise, data are stored separately for males (m) and females (f).

    aggregate_time: If not None, final data from multiple timesteps is aggregated
    into fewer output points (by e.g. sum, mean, median, etc.).

    Self.data: final results are stored in self.results, see finalize() and
    to_df() for usage.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name

        # Configuration for binning
        self.age_bins = sc.promotetoarray(age_bins)
        self.age_bin_labels = age_bin_labels
        self.age_bin_centers = None
        self.age_bin_lbl_to_idx = None

        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling

        # For sex and time aggregation
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Bookkeeping
        self.ti = 0
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = None
        self.yearvec = None
        self.agg_func = None
        self.sample = None
        self._apply = None

        # For internal data storage
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        """
        Called before the sim is fully initialized. Set up bins, create results,
        etc., but do not record data yet.
        """
        super().init_pre(sim)
        self.set_observation_interval(sim)
        # Decide on aggregation function
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }

        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1.0
            self.monitor_period = sim.dt

        # Build the year vector for final outputs
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        # If no time aggregation, we sample each time we call step(). Otherwise we accumulate
        # everything in "stocks" and do an aggregation at the end.
        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        self.nags = len(self.age_bins) - 1
        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Default states to record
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
            self.to_record.update(dict(alive=dict(path=("people",))))  # Always record alive

        # Create results objects
        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Cannot record {attrname} because 'path' is missing in to_record config.")
            # Determine label
            if attrname.startswith("ti"):
                attrlbl = attrname.replace("ti", "new")
            else:
                attrlbl = f"n_{attrname}"
            reslbl = specs.get("label", attrlbl)
            self.attrname_to_stockname[attrname] = attrlbl
            # If sex is aggregated or not
            if self.aggregate_sex:
                sexes = ["b"]
            else:
                sexes = ["f", "m"]

            # Create result arrays for the internal storage ("stocks") and final output
            for sex in sexes:
                # Internal (stock) results
                self.stocks += [
                    ss.Result(self.name, f"{sex}_{attrlbl}",
                              (self.stock_ntpts, self.nags),
                              dtype=specs.get("dtype", float),
                              scale=False, label=f"{sex}_{reslbl}")
                ]
                # Final user-facing results
                self.results += [
                    ss.Result(self.name, f"{sex}_{attrlbl}",
                              (self.ntpts, self.nags),
                              dtype=specs.get("dtype", float),
                              scale=True, label=f"{sex}_{reslbl}")
                ]

        # Also store the year vector
        self.results += [
            ss.Result(self.name, "yearvec", (self.ntpts,), dtype=float,
                      scale=False, label="Calendar years (float representation)")
        ]

        # Now that we know sexes are aggregated or not, pick the right function
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        if self.aggregate_sex:
            # record(b_vals, stock_name)
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            # record(f_vals, m_vals, stock_name)
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """
        Ensure record_from and record_until are valid, e.g. within sim start/stop.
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

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values separately.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        The main function for collecting data, if sexes are not aggregated.
        """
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
        """
        Main function for collecting data, if sexes are aggregated.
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
        If no time aggregation is specified, record only at certain intervals,
        e.g. every self.monitor_step steps.
        """
        if sim.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        If time-aggregation is specified, record data every step. We'll
        reduce it at finalize() time.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Applies the user-chosen aggregator (sum, mean, median, etc.) across sets
        of self.monitor_step consecutive time points in the 'stock' arrays.
        """
        if self.aggregate_time is None:
            return vals

        remainder = self.stock_ntpts % self.monitor_step
        reshaped_data = vals[:self.stock_ntpts - remainder].reshape(
            -1, self.monitor_step, self.nags
        )
        if remainder != 0:
            downsampled_main = self.agg_func(reshaped_data, axis=1)
            if downsampled_main.shape[0] == self.ntpts:
                return downsampled_main
            downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
            return np.vstack([downsampled_main, downsampled_remainder[None, :]])
        else:
            return self.agg_func(reshaped_data, axis=1)

    def apply(self, sim):
        """
        Called at each user step() by default. If current year is within
        record_from, record_until, record data.
        """
        if sim.year >= self.record_from and (sim.year <= self.record_until):
            self.sample(sim)
        return

    def finalize(self):
        """
        We finalize by aggregating or copying data from the 'stocks' to self.results,
        then store the yearvec, and call the parent's finalize.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize()
        return

    def to_df(self):
        """
        Convert final results to a pandas DataFrame with columns:
        label, x, age_bin_lb, age_bin_ub, age_bin_label, year

        Note: if you want fine-timestep data, see the internal 'stocks' structure.
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = dict(
                    label=res_name,
                    x=res_value[:, ab_idx],
                    age_bin_lb=self.age_bins[ab_idx],
                    age_bin_ub=self.age_bins[ab_idx + 1],
                    age_bin_label=self.age_bin_labels[ab_idx],
                    year=self.yearvec,
                )
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot results as bar plots across age bins for selected timepoints.

        If t_index is None, choose 5 random timepoints.

        Args:
            key (str): optional sub-key to filter the result dictionary.
            t_index (list): which time indexes from yearvec to plot.
            fig (Figure): existing figure, if not None
            style (str): plotting style
            fig_kw (dict): figure keywords
            plot_kw (dict): bar plot keywords
        """
        # Flatten results but skip yearvec
        flat = self.results.flatten()
        flat.pop('yearvec', None)

        # Basic figure geometry
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)

        yearvec = self.yearvec
        if t_index is None:
            if len(yearvec) > 2:
                t_index = np.random.choice(len(yearvec) - 1, 5, replace=False)
            else:
                t_index = [0]

        # Filter by key if provided
        if key is not None:
            tmp = {}
            for k, v in flat.items():
                if k.startswith(key):
                    tmp[k] = v
            flat = tmp

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes

            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (labelk, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    if tidx < len(yearvec):
                        ax.bar(
                            np.arange(len(self.age_bin_centers)),
                            res[tidx, :],
                            label=f"t={yearvec[tidx]:.3f}",
                            alpha=0.2,
                            **plot_kw
                        )
                        ax.set_xticks(np.arange(len(self.age_bin_centers)))
                        ax.set_xticklabels(self.age_bin_labels)
                ax.set_title(getattr(res, 'label', labelk))
                ax.set_xlabel('Age (years)')
                ax.legend()
            sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None,
                       style='fancy', fig_kw=None, plot_kw=None):
        """
        Illustrative (not fundamental) waterfall or ridgeline-like plot
        to show the evolution of an age distribution. This uses a kernel
        density estimate for demonstration.

        Args:
            key (str): optional filter for result keys
            max_timepoints (int): how many timepoints to sample if large
            fig (Figure): existing figure
            style (str): style for sc.options.with_style
            fig_kw (dict): figure creation kwargs
            plot_kw (dict): line/bar plot kwargs
        """
        from scipy.stats import gaussian_kde

        flat = self.results.flatten()
        flat.pop('yearvec', None)

        n_cols = int(np.ceil(np.sqrt(len(flat))))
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
            tmp = {}
            for k, v in flat.items():
                if k.startswith(key):
                    tmp[k] = v
            flat = tmp

        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(n=len(flat), nrows=1, make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            for ax, (labelk, res) in zip(axs, flat.items()):
                # Loop through the selected time points
                for idx, ti in enumerate(t_indices):
                    if ti < len(res):
                        data_ti = res[ti, :]
                        try:
                            # We create synthetic repeated data from the counts
                            resamples = np.random.choice(
                                self.age_bin_centers,
                                size=self.nags * 100,
                                p=data_ti / data_ti.sum() if data_ti.sum() > 0 else None
                            )
                            kde = gaussian_kde(resamples)
                            kde_data = kde(self.age_bin_centers)
                            kde_data = kde_data / kde_data.max() + y_scaling * idx
                            # Normalize data_ti as well
                            scaled_data = data_ti / data_ti.max() if data_ti.max() > 0 else data_ti
                            ax.fill_between(
                                self.age_bin_centers,
                                y_scaling * idx, kde_data, color='#2f72de', alpha=0.3
                            )
                            ax.bar(
                                self.age_bin_centers, scaled_data,
                                bottom=y_scaling * idx, color='#2f72de', alpha=0.3, edgecolor="white"
                            )
                            ax.plot(self.age_bin_centers, kde_data, color='black', alpha=0.7)
                        except:
                            pass

                ax.set_xlim([self.age_bins[0], self.age_bins[-1]])
                ax.set_xlabel('Age (years)')
                ax.set_yticks(y_scaling * np.arange(len(t_indices)))
                ax.set_yticklabels([f"{yearvec[t_i]:.2f}" for t_i in t_indices])
                ax.set_ylabel('Year index')
                ax.set_title(getattr(res, 'label', labelk))
            sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    Check that certain disease states remain mutually exclusive or collectively exhaustive.

    Useful primarily for debugging purposes (e.g., confirm that 'susceptible' and 'infected'
    do not overlap). If a violation is found, raises a ValueError.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def apply(self, sim):
        """
        Called each timestep. Check states that should be mutually exclusive or collectively exhaustive
        for the 'typhoid' disease. If a violation is found, raise ValueError.
        """
        if 'typhoid' not in sim.diseases:
            return

        typ = sim.diseases.typhoid

        # Some typical sets of boolean states that must not overlap
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('States should be mutually exclusive but are not (set 1).')
        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')
        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')
        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Check collectively exhaustive, ignoring dead
        coll_exh = (
            typ.unexposed | typ.susceptible | typ.prepatent |
            typ.acute | typ.subclinical | typ.chronic | typ.recovered |
            sim.people.dead
        ).all()
        if not coll_exh:
            raise ValueError('States should be collectively exhaustive but are not.')

        return

    def finalize(self):
        """
        Nothing special needed at finalize. If we wanted to store logs of each step's checks,
        we would handle that here.
        """
        super().finalize()
        return