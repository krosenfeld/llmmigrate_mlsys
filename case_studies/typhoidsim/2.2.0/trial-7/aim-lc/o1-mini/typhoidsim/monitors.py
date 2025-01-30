
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Module because they need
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


__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Module):
    """
    Base class for passive measurements / observation processes.

    Args:
        period (float or None): The period at which to perform measurements. If None, perform every step.
        **kwargs: Additional arguments passed to the base Module class.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Initialization steps before the simulation starts.

        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        return

    def step(self):
        """
        The main method called each simulation step to perform measurements.
        Must be implemented by subclasses.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def plot(self):
        """ Plot the accumulated measurement data. Must be implemented by subclasses. """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """ Convert the accumulated measurement data to a pandas DataFrame. Must be implemented by subclasses. """
        raise NotImplementedError(tyd.sorry_mssg)


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.

    For instance, in the Pakistan simulations with EMOD, a value of 0.6 * 0.75 *
    reporting_rate (EMOD parameter) is used for 60% blood culture sensitivity
    and 75% healthcare seeking. By default, scaling=1.0, as if we had
    perfect sampling of the whole population.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None, record_from=None,
                 record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None):
        """
        Initialize the histograms_by_age_sex_monitor.

        Args:
            age_bins (array-like): The edges of the age bins.
            age_bin_labels (list of str or None): Labels for the age bins. If None, they will be generated.
            to_record (dict or None): Dictionary specifying which states to record and their paths.
            record_from (float or None): The starting year to record data from.
            record_until (float or None): The ending year to record data until.
            aggregate_sex (bool): Whether to aggregate data across sexes.
            aggregate_time (str or None): How to aggregate data over time. Options: 'mean', 'min', 'max', 'median', 'sum', 'subsample'.
            scaling (float): Scaling factor for the recorded counts.
            resampling_period (float or None): The period for resampling measurements.
            name (str or None): Name of the monitor.
        """
        super().__init__(name=name)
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
        # Attributes that will be set later
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = None  # Number of age groups to record
        self.yearvec = None  # This monitor's year vector
        self.record = None
        self.agg_func = None
        self.sample = None
        self._apply = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)
        return

    def init_pre(self, sim):
        """
        Perform initialization steps before the simulation starts.

        Args:
            sim (Sim): The simulation instance.
        """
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
        if self.aggregate_time in set(aggregation_functions):
            self.monitor_step = round(self.resampling_period / sim.dt) if self.resampling_period else 1
            self.monitor_period = self.resampling_period if self.resampling_period else sim.dt
            self.agg_func = aggregation_functions.get(self.aggregate_time)
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Output year vector
        self.yearvec = sc.inclusiverange(self.record_from, self.record_until, self.monitor_period)

        if self.aggregate_time is None or self.aggregate_time == "subsample":
            self.sample = self._default_sampling
            self.ntpts = len(self.yearvec)
            self.stock_ntpts = len(self.yearvec)
        else:
            self.sample = self._aggregate_sampling
            self.ntpts = len(self.yearvec)  # Number of time points in the final result arrays
            self.stock_ntpts = len(sc.inclusiverange(self.record_from, self.record_until, sim.dt))  # Number of time points for the internal stock arrays

        self.nags = len(self.age_bins) - 1  # Number of age groups

        if self.age_bin_labels is None:
            self.age_bin_labels = tyu.generate_age_bin_labels(self.age_bins)

        # Save a mapping between human-readable age bin label and column index in the results array
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        if self.to_record is None:
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: {"path": ("diseases", "typhoid")} for state in states_of_interest}
            alive_dict = {"alive": {"path": ("people",)}}
            self.to_record.update(alive_dict)

        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            if "path" not in specs:
                raise ValueError(f"Will not be able to record {attrname} because 'path' is "
                                 f"missing in the `to_record` configuration dictionary.")

            else:
                res_dtype = float
                if "dtype" in specs:
                    res_dtype = specs["dtype"]
                if attrname.startswith("ti"):
                    attrlbl = attrname.replace("ti", "new")
                else:
                    attrlbl = f"n_{attrname}"

                reslbl = specs.get("label", attrlbl)
                self.attrname_to_stockname[attrname] = attrlbl

                if self.aggregate_sex:
                    sexes = ["b"]  # Aggregate both sexes
                else:
                    sexes = ["f", "m"]
                for sex in sexes:
                    self.stocks += [ss.Result(self.name, f"{sex}_{attrlbl}",
                                               (self.stock_ntpts, self.nags), dtype=res_dtype,
                                               scale=False, label=f"{sex}_{reslbl}")]

                    self.results += [
                        ss.Result(self.name, f"{sex}_{attrlbl}",
                                  (self.ntpts, self.nags), dtype=res_dtype,
                                  scale=True, label=f"{sex}_{reslbl}")]

        self.results += [ss.Result(self.name, "yearvec", (self.ntpts,),
                                   dtype=float, scale=False, label="Calendar years (float representation)")]
        # Configure the monitor
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Configure which recording function to use based on whether sex is aggregated.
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
        Set the observation interval based on record_from and record_until.

        Args:
            sim (Sim): The simulation instance.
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
        # Update
        self.record_from = start_year
        self.record_until = stop_year
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values separately.

        Args:
            f_vals (array): Values for females.
            m_vals (array): Values for males.
            stock_name (str): The name of the stock being recorded.
        """
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) values.

        Args:
            b_vals (array): Values aggregated across sexes.
            stock_name (str): The name of the stock being recorded.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Apply measurements by recording individual sexes.

        Args:
            sim (Sim): The simulation instance.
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
            f_vals = self.scaling * \
                     np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0]
            m_vals = self.scaling * \
                     np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0]

            stockname = self.attrname_to_stockname[attrname]
            self.record(f_vals, m_vals, stockname)
        return

    def _apply_aggregated_sexes(self, sim):
        """
        Apply measurements by aggregating sexes.

        Args:
            sim (Sim): The simulation instance.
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
            b_vals = self.scaling * \
                     np.histogram(sim.people.age[b_uids], bins=self.age_bins)[0]
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_vals, stockname)
        return

    def _default_sampling(self, sim):
        """
        Perform default sampling at each step based on the monitor_step.

        Args:
            sim (Sim): The simulation instance.
        """
        if self.monitor_step == 1 or self.ti % self.monitor_step == 0:
            self._apply(sim)
            self.ti += 1
        return

    def _aggregate_sampling(self, sim):
        """
        Perform aggregated sampling at each step.

        Args:
            sim (Sim): The simulation instance.
        """
        self._apply(sim)
        self.ti += 1
        return

    def aggregate(self, vals):
        """
        Aggregate the recorded values based on the specified aggregation function.

        Args:
            vals (array): The recorded values.

        Returns:
            array: The aggregated values.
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

    def finalize_results(self):
        """
        Finalize the recorded results by aggregating and storing them.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.aggregate(self.stocks[stock_name][:])
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Convert the recorded results to a pandas DataFrame.

        Returns:
            pd.DataFrame: The DataFrame containing all recorded statistics.
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                break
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
        Plot all recorded histograms.

        Args:
            key (str, optional): Filter results by key prefix.
            t_index (int or list of int, optional): Specific time indices to plot.
            fig (Figure, optional): Existing figure to plot on.
            style (str, optional): Matplotlib style to use.
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the plot.
        
        Returns:
            Figure: The Matplotlib figure object.
        """
        # Configuration
        flat = self.results.flatten()
        flat.pop('yearvec')
        n_cols = int(np.ceil(np.sqrt(len(flat))))  # Number of columns of axes
        default_figsize = np.array([8, 6])
        figsize_factor = np.clip((n_cols - 3) / 6 + 1, 1, 1.5)  # Scale the default figure size based on the number of rows and columns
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
                flat = {k: v for k, v in flat.items() if k.startswith(key) and k.name != "yearvec"}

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
                ax.plot(yearvec, res, **plot_kw, label=self.label)
                title = getattr(res, 'label', key)
                if res.module != 'sim':
                    try:
                        mod = {m.name: m for m in self.sim.modules}.get(res.module, None)
                        if mod:
                            modtitle = mod.__class__.__name__
                            title = f'{modtitle}: {title}'
                    except:
                        modtitle = res.module.title()
                        title = f'{modtitle}: {title}'
                ax.set_title(title)
                ax.set_xlabel('Year')
                ax.set_ylabel('Count')
                ax.legend()

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    Analyzer to track the consistency of state assignments.

    Checks mutually exclusive and collectively exhaustive states to ensure simulation integrity.
    """

    def __init__(self, **kwargs):
        """
        Initialize the states_consistency_monitor.

        Args:
            **kwargs: Additional arguments passed to the base Monitor class.
        """
        super().__init__(**kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def step(self):
        """
        Perform consistency checks each simulation step.
        """
        # Access the simulation instance
        sim = self.sim

        # Perform consistency checks
        self.check_states(sim)

        # Update internal state if necessary
        self.ti += 1
        return

    def check_states(self, sim):
        """
        Check states that should be mutually exclusive and collectively exhaustive.

        Args:
            sim (Sim): The simulation instance.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return
