
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Module instead of Analyzers because Analyzers have been deprecated.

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


class Monitor(ss.Module):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float/tuple/None): the period over which to sample or aggregate observations (not implemented yet)
        kwargs (dict): additional keyword arguments
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self):
        raise NotImplementedError(tyd.sorry_mssg)

    def finalize(self):
        raise NotImplementedError(tyd.sorry_mssg)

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

    Args:
        age_bins (array-like): defines the age groups
        age_bin_labels (list of str): optional, labels for the age groups
        to_record (dict): specify which states to record and their paths
        record_from (float): start year for recording
        record_until (float): end year for recording
        aggregate_sex (bool): whether to aggregate sexes
        aggregate_time (str): how to aggregate time ('mean', 'median', 'last', etc.)
        scaling (float): scaling factor for the counts
        resampling_period (float): how often to resample
        name (str): name of the monitor
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        super().__init__()
        self.name = "monitor_by_age_sex" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 100, 10)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{self.age_bins[i]}-{self.age_bins[i+1]}" for i in range(len(self.age_bins)-1)]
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
        self.yearvec = None  # This monitor yearvec
        self.record = None
        self.agg_func = None
        self.sample = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        self.configure_recording_functions()
        return

    def set_observation_interval(self, sim):
        """ Set the correction endpoints of the observation period recorded by this monitor"""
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
        # Update
        self.record_from = start_year
        self.record_until = stop_year
        return

    def configure_recording_functions(self):
        """ Select which function should be used for recording """
        if self.aggregate_sex:
            self.record = self._record_b
            self._apply = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self._apply = self._apply_individual_sexes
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
            self.monitor_step = round(self.resampling_period / sim.dt) if self.monitor_step is None else self.monitor_step
            self.monitor_period = self.resampling_period
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1  # every timestep
            self.monitor_period = sim.dt
            self.agg_func = None

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))

        if self.to_record is None:
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            alive_dict = dict(alive=dict(path=("people",)))
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = dict()
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Will not be able to record {attrname} because 'path' is "
                                 f"missing the `to_record` configuration dictionary.")

            else:
                res_dtype = np.float if "dtype" not in specs else specs["dtype"]
                if attrname.startswith("ti_"):
                    attrlbl = attrname.replace("ti_", "new_")
                else:
                    attrlbl = f"n_{attrname}"

                reslbl = specs["label"] if "label" in specs else attrlbl
                self.attrname_to_stockname[attrname] = attrlbl

                if self.aggregate_sex:
                    sexes = ["b"]   # aggregate both sexes
                else:
                    sexes = ["f", "m"]
                for sex in sexes:
                    self.stocks += [ss.Result(self.name, f"{sex}_{attrlbl}",
                                               (self.stock_ntpts, self.nags), dtype=res_dtype,
                                               scale=False, label=f"{sex}_{reslbl}"),]

                    self.results += [
                        ss.Result(self.name, f"{sex}_{attrlbl}",
                                  (self.ntpts, self.nags), dtype=res_dtype,
                                  scale=True, label=f"{sex}_{reslbl}"), ]

        self.results += [ss.Result(self.name, f"yearvec", (self.ntpts, ),
                                   dtype=float, scale=False, label=f"Calendar years (float representation)"), ]
        # Configure the monitor
        return

    def _default_sampling(self, sim):
        """ Record data every monitor_step timesteps """
        if (sim.t.ti % self.monitor_step) == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """ Aggregate data every monitor_step timesteps """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """ Aggregate the stock data according to agg_func """
        if self.agg_func is not None:
            remainder = self.stock_ntpts % self.monitor_step
            if remainder != 0:
                reshaped_data = vals[:self.stock_ntpts - remainder].reshape(-1, self.monitor_step, self.nags)
                downsampled_main = self.agg_func(reshaped_data, axis=1)
                downsampled_remainder = self.agg_func(vals[-remainder:], axis=0)
                return np.vstack([downsampled_main, downsampled_remainder[None, :]])
            else:
                reshaped_data = vals.reshape(-1, self.monitor_step, self.nags)
                return self.agg_func(reshaped_data, axis=1)
        else:
            return vals

    def _record_fm(self, f_vals, m_vals, stock_name):
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """ Record data separately for females and males """
        ti = sim.t.ti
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
            f_vals = self.scaling * \
                     np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * \
                     np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """ Record data aggregated across sexes """
        ti = sim.t.ti
        living_folks = sim.people.alive

        for attrname, specs in sorted(self.to_record.items()):
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                b_uids = ((vals == ti) & living_folks).uids
            else:
                b_uids = (vals & living_folks).uids
            b_vals = self.scaling * \
                     np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.record_from and (sim.t.now('year') <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        for stock_name in self.stocks:
            self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:]) if self.agg_func is not None else self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """ Transform results to a pandas dataframe """
        #TODO: export year bin information too, will be useful for calibration
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                break
            for ab_idx in range(res_value.shape[1]):
                data = {"label": res_name,
                        "x": res_value[:, ab_idx],
                        "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                        "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                        "age_bin_label": self.age_bin_labels[ab_idx],
                        "year": self.yearvec}
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the Sim object after the simulation has run

        Args:
            key (str): the results key to plot (by default, all)
            t_index (int): the time index in the monitor's yearvec vector
            fig (Figure): if provided, plot results into an existing figure
            style (str): the plotting style to use (default "fancy"; other options are "simple", None, or any Matplotlib style)
            fig_kw (dict): passed to ``plt.subplots()``
            plot_kw (dict): passed to ``plt.plot()``
        """
        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')
        n_cols = np.ceil(np.sqrt(len(flat)))  # Number of columns of axes
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1,
                                 1.5)  # Scale the default figure size based on the number of rows and columns
        figsize = default_figsize * figsize_factor
        fig_kw = sc.mergedicts({'figsize': figsize}, fig_kw)
        plot_kw = sc.mergedicts({'lw': 2}, plot_kw)

        # Time vector
        yearvec = self.yearvec

        if t_index is None:
            t_index = np.random.choice(len(yearvec)-2, 5, replace=False)  # Pick five time points to plot
        # Do the plotting
        with sc.options.with_style(style):
            if key is not None:
                flat = {k: v for k, v in flat.items() if (key.lower() in k)}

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
                # Plot data if available
                if self.data is not None and key in self.data:
                    df = self.data[key]
                    ax.scatter(df['year'], df['x'], **plot_kw)

                # Plot results
                ax.plot(res.timevec, res.x, **plot_kw, label=self.label)
                if len(res.full_label) > 26:
                    label = res.label # Maybe shorten
                else:
                    label = res.full_label
                ax.set_title(label)
                sc.commaticks(ax)
                if res.has_dates:
                    sc.dateformatter(ax, xmin=0)

        sc.figlayout(fig=fig)
        return ss.return_fig(fig)


class states_consistency_monitor(Monitor):
    """ Monitor to ensure states are mutually exclusive and collectively exhaustive -- use for debugging purposes """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self, sim=None):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        sim = self.sim
        typ = sim.diseases.typhoid

        # Mutually exclusive estates
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered
                      ).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError(
                'Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError(
                'States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError(
                'States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError(
                'States Immune and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
                    ).all()

        if not coll_exh:
            raise ValueError(
                'Individual Boolean States should be collectively exhaustive but are not.')

        checkall = np.array(
            [mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return

    def finalize(self):
        """ Finalize the monitor after simulation """
        super().finalize()
        return
