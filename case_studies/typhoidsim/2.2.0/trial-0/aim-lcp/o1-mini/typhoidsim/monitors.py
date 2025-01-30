
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers anyway because they need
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

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu


__all__ = ["Monitor", "histograms_by_age_sex_monitor", "states_consistency_monitor"]


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float or None): Observation period in simulation timesteps.
        kwargs (dict): Additional keyword arguments passed to the ss.Analyzer base class.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance in the Pakistan simulations with EMOD a value of 0.6 * 0.75 *
    reporting_rate (emod parameter) is used 60% blood culture sensitivity
    and 75% health care seeking. By default scaling=1.0, as if we had
    perfect sampling of the whole population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.linspace(0, 100, 21)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0
        # Attributes that will be set later
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = len(self.age_bins) - 1  # Number of age groups to record
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt
            self.agg_func = None

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from or sim.pars.start,
                                         self.record_until or sim.pars.stop,
                                         self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from or sim.pars.start,
                                                    self.record_until or sim.pars.stop,
                                                    sim.dt))

        if self.to_record is None:
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people", "alive")))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Will not be able to record {attrname} because 'path' is "
                                 f"missing the `to_record` configuration dictionary.")
            else:
                res_dtype = specs.get("dtype", float)
                if attrname.startswith("ti_"):
                    attrlbl = attrname.replace("ti_", "new_")
                else:
                    attrlbl = f"n_{attrname}"

                reslbl = specs.get("label", attrlbl)
                self.attrname_to_stockname[attrname] = attrlbl

                sexes = ["b"] if self.aggregate_sex else ["f", "m"]
                for sex in sexes:
                    stock_name = f"{sex}_{attrlbl}"
                    self.stocks += [ss.Result(name=stock_name,
                                              label=f"{sex}_{reslbl}",
                                              shape=(self.stock_ntpts, self.nags),
                                              dtype=res_dtype,
                                              scale=False)]
                    self.results += [ss.Result(name=stock_name,
                                               label=f"{sex}_{reslbl}",
                                               shape=(self.ntpts, self.nags),
                                               dtype=res_dtype,
                                               scale=True)]

        # Add yearvec to results
        self.results += [ss.Result(name="yearvec",
                                   label="Calendar years (float representation)",
                                   shape=(self.ntpts,),
                                   dtype=float,
                                   scale=False)]

        # Configure the monitor
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Configure the recording functions based on settings """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """ Set the observation period based on record_from and record_until """
        start_year = self.record_from if self.record_from is not None else sim.pars.start
        stop_year = self.record_until if self.record_until is not None else sim.pars.stop

        # Ensure start and stop are within simulation bounds
        start_year = max(start_year, sim.pars.start)
        stop_year = min(stop_year, sim.pars.stop)

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        ti = self.ti
        living_folks = sim.people.alive.uids
        living_males = sim.people.male.uids
        living_females = sim.people.female.uids

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_infected"):
                f_uids = ((vals == ti) & sim.people.female).uids
                m_uids = ((vals == ti) & sim.people.male).uids
            else:
                f_uids = (vals & sim.people.female).uids
                m_uids = (vals & sim.people.male).uids

            # Histogram for females
            f_hist, _ = np.histogram(sim.people.age[f_uids], bins=self.age_bins)
            f_vals = self.scaling * f_hist
            # Histogram for males
            m_hist, _ = np.histogram(sim.people.age[m_uids], bins=self.age_bins)
            m_vals = self.scaling * m_hist

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        ti = self.ti
        living_folks = sim.people.alive.uids

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_infected"):
                b_uids = ((vals == ti) & sim.people.female).uids | ((vals == ti) & sim.people.male).uids
            else:
                b_uids = (vals & sim.people.female).uids | (vals & sim.people.male).uids

            # Histogram for both sexes
            b_hist, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)
            b_vals = self.scaling * b_hist

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        if self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        # Stores everything, then aggregates at the end
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        if self.agg_func is None:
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

    def apply(self, sim):
        current_year = sim.t.now("year")
        if (self.record_from is None or current_year >= self.record_from) and \
           (self.record_until is None or current_year <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """ Transform results to a pandas dataframe """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                    "age_bin_ub": self.age_bins[ab_idx + 1],  # Upper bound
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the Monitor object after the simulation has run

        Args:
            key (str): the results key to plot (by default, all)
            t_index (int or list of ints): the time index/indices in the monitor's yearvec vector
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.figure()``
            plot_kw (dict): passed to ``plt.bar()`` and ``plt.set_xticks()``
        """
        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')

        # Handle multiple time indices
        if isinstance(t_index, int):
            t_index = [t_index]
        elif isinstance(t_index, list):
            t_index = t_index
        else:
            # Default to random selection if not provided
            max_picks = min(5, len(self.yearvec))
            t_index = np.random.choice(len(self.yearvec), size=max_picks, replace=False).tolist()

        # Set figure defaults
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([12, 8])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'color': '#2f72de', 'alpha': 0.6}, plot_kw)

        # Do the plotting
        with sc.options.with_style(style):
            if key is not None:
                if isinstance(key, str):
                    flat = {k: v for k, v in flat.items() if key.lower() in k}
                else:
                    flat = {k.lower(): flat[k.lower()] for k in key}

            # Get the figure
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Do the plotting
            for ax, (key, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(self.age_bin_centers, res[tidx, :], **plot_kw, label=f"t={self.yearvec[tidx]:.2f}", width=(self.age_bins[1]-self.age_bins[0])/2)
                ax.set_xticks(self.age_bin_centers)
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_xlabel('Age (years)')
                ax.set_ylabel('Count')
                ax.set_title(key)
                ax.legend()

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """ Analyzer to track state consistency -- ensure mutually exclusive and exhaustive states """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        # Assuming 'typhoid' is the disease of interest
        ty = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(ty.unexposed & ty.susceptible & ty.prepatent & ty.acute &
                      ty.subclinical & ty.chronic & ty.recovered & sim.people.dead).all()
        mut_exc_2 = ~(ty.asymptomatic & ty.symptomatic).all()
        mut_exc_3 = ~(ty.susceptible & ty.infected).all()
        mut_exc_4 = ~(ty.unexposed & ty.infected).all()

        if mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if mut_exc_4:
            raise ValueError('States Immune and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (ty.unexposed | ty.susceptible | ty.prepatent | ty.acute |
                    ty.subclinical | ty.chronic | ty.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        # Final success flag
        self.success = mut_exc_1 and mut_exc_2 and mut_exc_3 and mut_exc_4 and coll_exh
        return


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance in the Pakistan simulations with EMOD a value of 0.6 * 0.75 *
    reporting_rate (emod parameter) is used 60% blood culture sensitivity
    and 75% health care seeking. By default scaling=1.0, as if we had
    perfect sampling of the whole population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.linspace(0, 100, 21)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period
        self.ti = 0
        # Attributes that will be set later
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags = len(self.age_bins) - 1  # Number of age groups to record
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.set_observation_interval(sim)
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt
            self.agg_func = None

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from or sim.pars.start,
                                         self.record_until or sim.pars.stop,
                                         self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from or sim.pars.start,
                                                    self.record_until or sim.pars.stop,
                                                    sim.dt))

        if self.to_record is None:
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people", "alive")))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Will not be able to record {attrname} because 'path' is "
                                 f"missing the `to_record` configuration dictionary.")
            else:
                res_dtype = specs.get("dtype", float)
                if attrname.startswith("ti_"):
                    attrlbl = attrname.replace("ti_", "new_")
                else:
                    attrlbl = f"n_{attrname}"

                reslbl = specs.get("label", attrlbl)
                self.attrname_to_stockname[attrname] = attrlbl

                sexes = ["b"] if self.aggregate_sex else ["f", "m"]
                for sex in sexes:
                    stock_name = f"{sex}_{attrlbl}"
                    self.stocks += [ss.Result(name=stock_name,
                                              label=f"{sex}_{reslbl}",
                                              shape=(self.stock_ntpts, self.nags),
                                              dtype=res_dtype,
                                              scale=False)]
                    self.results += [ss.Result(name=stock_name,
                                               label=f"{sex}_{reslbl}",
                                               shape=(self.ntpts, self.nags),
                                               dtype=res_dtype,
                                               scale=True)]

        # Add yearvec to results
        self.results += [ss.Result(name="yearvec",
                                   label="Calendar years (float representation)",
                                   shape=(self.ntpts,),
                                   dtype=float,
                                   scale=False)]

        # Configure the monitor
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """ Configure the recording functions based on settings """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
        return

    def set_observation_interval(self, sim):
        """ Set the observation period based on record_from and record_until """
        start_year = self.record_from if self.record_from is not None else sim.pars.start
        stop_year = self.record_until if self.record_until is not None else sim.pars.stop

        # Ensure start and stop are within simulation bounds
        start_year = max(start_year, sim.pars.start)
        stop_year = min(stop_year, sim.pars.stop)

        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        ti = self.ti
        living_folks = sim.people.alive.uids
        living_males = sim.people.male.uids
        living_females = sim.people.female.uids

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Retrieve the values using the path
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                f_uids = (vals == ti & sim.people.female).uids
                m_uids = (vals == ti & sim.people.male).uids
            else:
                f_uids = (vals & sim.people.female).uids
                m_uids = (vals & sim.people.male).uids

            # Histogram for females
            f_hist, _ = np.histogram(sim.people.age[f_uids].raw, bins=self.age_bins)
            f_vals = self.scaling * f_hist
            # Histogram for males
            m_hist, _ = np.histogram(sim.people.age[m_uids].raw, bins=self.age_bins)
            m_vals = self.scaling * m_hist

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        ti = self.ti
        living_folks = sim.people.alive.uids

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            # Retrieve the values using the path
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & sim.people.female).uids | ((vals == ti) & sim.people.male).uids
            else:
                b_uids = (vals & sim.people.female).uids | (vals & sim.people.male).uids

            # Histogram for both sexes
            b_hist, _ = np.histogram(sim.people.age[b_uids].raw, bins=self.age_bins)
            b_vals = self.scaling * b_hist

            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        if self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        # Stores everything, then aggregates at the end
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        if self.agg_func is None:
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

    def apply(self, sim):
        current_year = sim.t.now("year")
        if (self.record_from is None or current_year >= self.record_from) and \
           (self.record_until is None or current_year <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """ Transform results to a pandas dataframe """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(res_value.shape[1]):
                data = {
                    "label": res_name,
                    "x": res_value[:, ab_idx],
                    "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                    "age_bin_ub": self.age_bins[ab_idx + 1],  # Upper bound
                    "age_bin_label": self.age_bin_labels[ab_idx],
                    "year": self.yearvec
                }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the Monitor object after the simulation has run

        Args:
            key (str): the results key to plot (by default, all)
            t_index (int or list of ints): the time index/indices in the monitor's yearvec vector
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.figure()``
            plot_kw (dict): passed to ``plt.bar()`` and ``plt.set_xticks()``
        """
        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')

        # Handle multiple time indices
        if isinstance(t_index, int):
            t_index = [t_index]
        elif isinstance(t_index, list):
            t_index = t_index
        else:
            # Default to random selection if not provided
            max_picks = min(5, len(self.yearvec))
            t_index = np.random.choice(len(self.yearvec), size=max_picks, replace=False).tolist()

        # Set figure defaults
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = np.array([12, 8])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'color': '#2f72de', 'alpha': 0.6}, plot_kw)

        # Do the plotting
        with sc.options.with_style(style):
            if key is not None:
                if isinstance(key, str):
                    flat = {k: v for k, v in flat.items() if key.lower() in k}
                else:
                    flat = {k.lower(): flat[k.lower()] for k in key}

            # Get the figure
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **fig_kw)
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Do the plotting
            for ax, (key, res) in zip(axs, flat.items()):
                for tidx in sorted(t_index):
                    ax.bar(self.age_bin_centers, res[tidx, :], **plot_kw, label=f"t={self.yearvec[tidx]:.2f}", width=(self.age_bins[1]-self.age_bins[0])/2)
                ax.set_xticks(self.age_bin_centers)
                ax.set_xticklabels(self.age_bin_labels, rotation=45)
                ax.set_xlabel('Age (years)')
                ax.set_ylabel('Count')
                ax.set_title(key)
                ax.legend()

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """ Analyzer to track state consistency -- ensure mutually exclusive and exhaustive states """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        # Assuming 'typhoid' is the disease of interest
        ty = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(ty.unexposed.values & ty.susceptible.values & ty.prepatent.values &
                      ty.acute.values & ty.subclinical.values & ty.chronic.values & ty.recovered.values &
                      sim.people.dead.values).any()
        mut_exc_2 = ~(ty.asymptomatic.values & ty.symptomatic.values).any()
        mut_exc_3 = ~(ty.susceptible.values & ty.infected.values).any()
        mut_exc_4 = ~(ty.unexposed.values & ty.infected.values).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Immune and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (ty.unexposed | ty.susceptible | ty.prepatent | ty.acute |
                    ty.subclinical | ty.chronic | ty.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        # Final success flag
        self.success = not (mut_exc_1 or mut_exc_2 or mut_exc_3 or mut_exc_4) and coll_exh
        return
