
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Analyzers because they need
to be executed in a specific part of the simulation workflow.
"""

import numpy as np
import pandas as pd

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd
import typhoidsim.utils as tyu

__all__ = ["states_consistency_monitor", "histograms_by_age_sex_monitor"]


class Monitor(ss.Analyzer):
    """
    Base class for passive measurements / observation processes.

    These Analyzers are intended for monitoring simulations without altering them.

    Derived classes should implement the `plot()` and `to_df()` methods.
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        """
        Initialize before the simulation starts.
        """
        super().init_pre(sim)
        return

    def plot(self):
        """
        Plot the results. Must be implemented by derived classes.
        """
        raise NotImplementedError("Plot method must be implemented by the derived class.")

    def to_df(self):
        """
        Convert the results to a Pandas DataFrame. Must be implemented by derived classes.
        """
        raise NotImplementedError("to_df method must be implemented by the derived class.")


class histograms_by_age_sex_monitor(Monitor):
    """
    Records statistics (counts) by age and sex for each timestep.

    Scaling is a number to adjust the number of cases for imperfect sampling/testing
    in the real-world.
    """

    def __init__(self, age_bins=None, age_bin_labels=None, to_record=None,
                 record_from=None, record_until=None, aggregate_sex=False, aggregate_time=None, scaling=1.0,
                 resampling_period=None,
                 name=None, **kwargs):
        super().__init__(**kwargs)
        self.name = "histograms_by_age_sex_monitor" if name is None else name

        # Define age bins and labels
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.array([0, 15, 30, 45, 60, 75, 90, 105])
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else [f"{self.age_bins[i]}-{self.age_bins[i+1]}" for i in range(len(self.age_bins)-1)]
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0

        # Define what to record
        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time
        self.resampling_period = resampling_period

        # Define which states to record if not provided
        if self.to_record is None:
            states_of_interest = ["ti_infected", "infected",
                                  "ti_prepatent", "prepatent",
                                  "ti_acute", "acute", "ti_subclinical", "subclinical",
                                  "ti_chronic", "chronic",
                                  "ti_recovered", "recovered"]
            self.to_record = {state: dict(path=("diseases", "typhoid")) for state in states_of_interest}
            self.to_record.update({"alive": dict(path=("people",))})

        # Mapping from attribute names to stock names
        self.attrname_to_stockname = {}
        for attrname, specs in self.to_record.items():
            path = specs.get("path")
            if path is None:
                raise ValueError(f"Missing 'path' for {attrname} in to_record.")
            label = specs.get("label", attrname)
            stockname = f"n_{attrname}"
            self.attrname_to_stockname[attrname] = stockname
            if self.aggregate_sex:
                # Aggregate both sexes
                self.results += [ss.Result(name=stockname,
                                           label=f"both_sex_{label}",
                                           shape=(None, len(self.age_bin_centers)),
                                           dtype=int, scale=True)]
            else:
                # Separate by sex
                self.results += [
                    ss.Result(name=f"f_{stockname}",
                              label=f"female_{label}",
                              shape=(None, len(self.age_bin_centers)),
                              dtype=int, scale=True),
                    ss.Result(name=f"m_{stockname}",
                              label=f"male_{label}",
                              shape=(None, len(self.age_bin_centers)),
                              dtype=int, scale=True)
                ]

        # Additional setup
        self.monitor_step = None
        self.monitor_period = None
        self.ntpts = None
        self.nags = len(self.age_bin_centers)
        self.yearvec = None
        self.record = None
        self.agg_func = None
        self.sample = None
        self.stock_ntpts = None
        self.ti = 0
        self.summary = None

        # Configure sampling and aggregation
        self.configure_recording_functions()
        return

    def configure_recording_functions(self):
        """
        Configure which recording function to use based on aggregation settings.
        """
        aggregation_functions = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "sum": np.sum,
            "subsample": None
        }
        if self.aggregate_time in aggregation_functions:
            self.agg_func = aggregation_functions.get(self.aggregate_time)
            if self.monitor_step is None and self.resampling_period is not None:
                self.monitor_step = round(self.resampling_period / self.sim.dt)
                self.monitor_period = self.resampling_period
            else:
                self.monitor_step = 1
                self.monitor_period = self.sim.dt
        else:
            self.agg_func = None
            self.monitor_step = 1
            self.monitor_period = self.sim.dt
        return

    def set_observation_interval(self, sim):
        """
        Set the observation interval based on record_from and record_until.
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

    def init_post(self):
        """
        Post-initialization steps: define observation intervals and setup Results.
        """
        super().init_post()
        sim = self.sim

        # Set observation interval
        self.set_observation_interval(sim)

        # Determine monitoring steps
        if self.resampling_period is not None:
            self.monitor_step = round(self.resampling_period / sim.dt)
            self.monitor_period = self.resampling_period
        else:
            self.monitor_step = 1
            self.monitor_period = sim.dt

        # Define time vector for the monitor
        self.yearvec = np.arange(self.record_from, self.record_until + self.monitor_period, self.monitor_period)

        # Set which function to use for recording
        if self.aggregate_sex:
            self.record = self._record_b
            self.apply_func = self._apply_aggregated_sexes
        else:
            self.record = self._record_fm
            self.apply_func = self._apply_individual_sexes

        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male counts into the respective Results.
        """
        if f_vals is not None:
            self.results[f"f_{stock_name}"].values[self.ti, :] += f_vals
        if m_vals is not None:
            self.results[f"m_{stock_name}"].values[self.ti, :] += m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record aggregated (both sexes) counts into the respective Result.
        """
        if b_vals is not None:
            self.results[f"b_{stock_name}"].values[self.ti, :] += b_vals
        return

    def _apply_individual_sexes(self, sim):
        """
        Apply results separately to females and males.
        """
        ti = self.ti
        people = sim.people
        living_females = people.female & people.alive
        living_males = people.male & people.alive

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = tyu.get_attr_vals(sim, path, attrname)
            if attrname.startswith("ti_"):
                # New cases at this timestep
                f_uids = ((vals == ti) & living_females).uids
                m_uids = ((vals == ti) & living_males).uids
            else:
                # Existing cases
                f_uids = (vals & living_females).uids
                m_uids = (vals & living_males).uids

            # Histogram counts for females
            f_counts, _ = np.histogram(sim.people.age[f_uids], bins=self.age_bins)
            # Histogram counts for males
            m_counts, _ = np.histogram(sim.people.age[m_uids], bins=self.age_bins)
            # Apply scaling
            f_counts = (self.scaling * f_counts).astype(int)
            m_counts = (self.scaling * m_counts).astype(int)
            # Record counts
            stockname = self.attrname_to_stockname[attrname]
            self.record(f_counts, m_counts, stockname)

        return

    def _apply_aggregated_sexes(self, sim):
        """
        Apply results to aggregated sexes.
        """
        ti = self.ti
        people = sim.people
        living_folks = people.alive

        for attrname, specs in sorted(self.to_record.items()):
            path = specs["path"]
            vals = tyu.get_attr_vals(sim, path, attrname)
            if attrname.startswith("ti_"):
                # New cases at this timestep
                b_uids = ((vals == ti) & living_folks).uids
            else:
                # Existing cases
                b_uids = (vals & living_folks).uids

            # Histogram counts for both sexes
            b_counts, _ = np.histogram(sim.people.age[b_uids], bins=self.age_bins)
            # Apply scaling
            b_counts = (self.scaling * b_counts).astype(int)
            # Record counts
            stockname = self.attrname_to_stockname[attrname]
            self.record(b_counts, None, stockname)

        return

    def sample(self, sim):
        """
        Sample data based on the current timestep.
        """
        if (sim.ti % self.monitor_step) == 0:
            self.apply_func(sim)
            self.ti += 1
        return

    def apply(self, sim):
        """
        Apply sampling function if within observation interval.
        """
        current_year = sim.t.now('year')
        if (current_year >= self.record_from) and (current_year <= self.record_until):
            self.sample(sim)
        return

    def finalize_results(self):
        """
        After simulation, finalize the results, e.g., aggregate if needed.
        """
        # If there is an aggregation function, apply it
        if self.agg_func is not None:
            for res in self.results.values():
                # Assuming res.shape[0] is time, res.shape[1] is age
                res.values = self.agg_func(res.values, axis=0)

        # Add year vector to results
        self.results["yearvec"].values = self.yearvec

        # Finalize the results
        super().finalize_results()
        return

    def to_df(self):
        """
        Convert the results to a Pandas DataFrame.
        """
        df = pd.DataFrame()
        for key, result in self.results.items():
            if key == "yearvec":
                df["year"] = result.values
            else:
                for sex in ['f', 'm'] if not self.aggregate_sex else ['b']:
                    df[f"{sex}_{key}"] = result.values[:, :]
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot all results in the Sim object after the simulation has run.

        Args:
            key (str/list): specific Result keys to plot (default: all)
            t_index (array-like): specific time indices to plot (default: select a few representative time points)
            fig (Figure): existing figure to plot into
            style (str): plotting style
            fig_kw (dict): passed to `plt.subplots()`
            plot_kw (dict): passed to `plt.bar()`

        Returns:
            fig (Figure): the figure object
        """
        self.check_results_ready('Please run the sim before plotting.')
        flat = self.results.flatten()
        
        if key is not None:
            if isinstance(key, str):
                flat = {k: v for k, v in flat.items() if k.startswith(key)}
            else:
                flat = {k: v for k, v in flat.items() if k in key}
        
        n_cols = int(np.ceil(np.sqrt(len(flat))))
        default_figsize = (8, 6)
        fig_kw = sc.mergedicts({'figsize': default_figsize}, fig_kw or {})
        plot_kw = sc.mergedicts({'alpha': 0.6}, plot_kw or {})
        
        # Choose which time indices to plot
        if t_index is None:
            if len(self.yearvec) <= 16:
                t_index = np.arange(len(self.yearvec))
            else:
                t_index = np.linspace(0, len(self.yearvec)-1, num=16, dtype=int)
        
        # Get the figure
        if fig is None:
            fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=fig_kw.get('figsize'))
            if n_cols == 1:
                axs = [axs]
            else:
                axs = axs.flatten()
        else:
            axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]
        
        for ax, (key, res) in zip(axs, flat.items()):
            if key == "yearvec":
                continue
            for ti in t_index:
                if self.aggregate_sex:
                    # Aggregate sexes
                    counts = res.values[ti, :]
                    ax.bar(self.age_bin_centers, counts, alpha=plot_kw['alpha'], label=f"t={self.yearvec[ti]:.1f}")
                else:
                    # Separate sexes
                    f_counts = res.values[ti, :]
                    m_counts = self.results[f"m_{key}"].values[ti, :]
                    ax.bar(self.age_bin_centers, f_counts, alpha=plot_kw['alpha'], label=f"Female t={self.yearvec[ti]:.1f}", color='blue')
                    ax.bar(self.age_bin_centers, m_counts, alpha=plot_kw['alpha'], label=f"Male t={self.yearvec[ti]:.1f}", color='red')
            ax.set_title(key)
            ax.set_xlabel("Age Group")
            ax.set_ylabel("Count")
            ax.set_xticks(self.age_bin_centers)
            ax.set_xticklabels(self.age_bin_labels, rotation=45)
            ax.legend()
            sc.commaticks(ax)
            if res.has_dates:
                sc.dateformatter(ax)
        
        sc.figlayout(fig=fig)
        return fig

    def plot_waterfall(self, key=None, max_timepoints=16, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot a waterfall plot showing the evolution of the distribution of
        a given metric (e.g., number of new acute cases) with respect to age.
        """
        # Implementation placeholder: To be implemented as needed
        raise NotImplementedError("Waterfall plotting is not yet implemented for histograms_by_age_sex_monitor.")


class states_consistency_monitor(Monitor):
    """
    An Analyzer to check mutual exclusivity and collectively exhaustiveness of states.
    
    Ensures that the disease states are properly configured in the simulation.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency_monitor'
        self.success = True
        return

    def update_results(self, sim):
        """
        Update results by applying consistency checks.
        """
        self.apply(sim)
        return

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        Raises errors if inconsistencies are found.
        """
        typhoid = sim.diseases.typhoid

        # Mutually exclusive states
        mut_exc_1 = ~(typhoid.unexposed & typhoid.susceptible & typhoid.prepatent & typhoid.acute &
                      typhoid.subclinical & typhoid.chronic & typhoid.recovered).any()
        mut_exc_2 = ~(typhoid.asymptomatic & typhoid.symptomatic).any()
        mut_exc_3 = ~(typhoid.susceptible & typhoid.infected).any()
        mut_exc_4 = ~(typhoid.unexposed & typhoid.infected).any()

        if not mut_exc_1:
            raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError('States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError('States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError('States Unexposed and Infected should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typhoid.unexposed | typhoid.susceptible | typhoid.prepatent |
                   typhoid.acute | typhoid.subclinical | typhoid.chronic |
                   typhoid.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        checkall = np.array([mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return
