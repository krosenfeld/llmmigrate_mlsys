
"""
Define "passive" observation methods that do not interfere with the course
of a disease or with a simulation.

These classes are derived from starsim's Module to integrate seamlessly
with the updated simulation workflow.

This module emphasizes a functional distinction between classes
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
        period (int or None): The frequency (in timesteps) at which to record observations. If None, records every timestep.
        **kwargs: Additional keyword arguments passed to the ss.Module initializer.
    """
    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.next_record = 0 if period is not None else None
        return

    def init_pre(self, sim):
        """
        Initialize the monitor before the simulation starts.

        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        return

    def step(self, sim):
        """
        Execute a single timestep of the simulation.

        Args:
            sim (Sim): The simulation instance.

        This method should be overridden by subclasses to implement specific monitoring behavior.
        """
        if self.period is None or sim.ti >= self.next_record:
            self.record(sim)
            if self.period is not None:
                self.next_record += self.period
        return

    def record(self, sim):
        """
        Record observations at the current timestep.

        Args:
            sim (Sim): The simulation instance.

        This method should be overridden by subclasses to implement specific recording behavior.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def plot(self):
        """
        Plot the recorded observations.

        This method should be overridden by subclasses to implement specific plotting behavior.
        """
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        """
        Export the recorded observations as a pandas DataFrame.

        This method should be overridden by subclasses to implement specific data exporting behavior.
        """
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
                 name=None, **kwargs):
        super().__init__(period=resampling_period, name=name, **kwargs)
        self.name = "histograms_by_age_sex_monitor" if name is None else name
        self.age_bins = sc.promotetoarray(age_bins) if age_bins is not None else np.arange(0, 100, 5)
        self.age_bin_labels = age_bin_labels if age_bin_labels is not None else tyu.generate_age_bin_labels(self.age_bins)
        self.age_bin_centers = (self.age_bins[:-1] + self.age_bins[1:]) / 2.0
        self.age_bin_lbl_to_idx = {lbl: idx for idx, lbl in enumerate(self.age_bin_labels)}

        self.to_record = to_record
        self.record_from = record_from
        self.record_until = record_until
        self.scaling = scaling
        self.aggregate_sex = aggregate_sex
        self.aggregate_time = aggregate_time

        # Attributes that will be set later
        self.monitor_step = None  # number of "dt" that fit in one resampling period
        self.monitor_period = None
        self.ntpts = None  # Number of timepoints to record
        self.nags  = len(self.age_bins) - 1  # Number of age groups to record
        self.yearvec = None  # This monitor's yearvec
        self.record = None
        self.agg_func = None
        self.sample = None
        self.stock_ntpts = None
        self.stocks = ss.Results(self.name)

        self.initialize_recording()
        return

    def initialize_recording(self):
        """
        Initialize the recording setup based on parameters.
        """
        if self.aggregate_time in ['mean', 'median', 'last', 'sum']:
            aggregation_functions = {
                "mean": np.mean,
                "min": np.min,
                "max": np.max,
                "median": np.median,
                "sum": np.sum
            }
            self.agg_func = aggregation_functions.get(self.aggregate_time, None)
        else:
            self.agg_func = None  # Default to no aggregation

        if self.aggregate_sex:
            self.record = self._record_b
            self.stocks = ss.Results(self.name)
            for attrname, specs in sorted(self.to_record.items()):
                if "path" not in specs:
                    raise ValueError(f"Cannot record {attrname} because 'path' is missing in to_record configuration.")
                res_dtype = float  # Assuming counts are integers but stored as floats for flexibility
                reslbl = specs.get("label", attrname)
                self.stocks += [
                    ss.Result(f"b_{attrname}", dtype=res_dtype, shape=(self.ntpts, self.nags),
                              scale=False, label=f"both_sexes_{reslbl}")
                ]
        else:
            self.record = self._record_fm
            self.stocks = ss.Results(self.name)
            for attrname, specs in sorted(self.to_record.items()):
                if "path" not in specs:
                    raise ValueError(f"Cannot record {attrname} because 'path' is missing in to_record configuration.")
                res_dtype = float
                reslbl = specs.get("label", attrname)
                self.stocks += [
                    ss.Result(f"f_{attrname}", dtype=res_dtype, shape=(self.ntpts, self.nags),
                              scale=False, label=f"females_{reslbl}"),
                    ss.Result(f"m_{attrname}", dtype=res_dtype, shape=(self.ntpts, self.nags),
                              scale=False, label=f"males_{reslbl}")
                ]

    def set_observation_interval(self, sim):
        """
        Set the correction endpoints of the observation period recorded by this monitor.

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

        self.record_from = start_year
        self.record_until = stop_year
        return

    def record(self, sim):
        """
        Record observations at the current timestep.

        Args:
            sim (Sim): The simulation instance.
        """
        if sim.t.year < self.record_from or sim.t.year > self.record_until:
            return

        typ = sim.diseases.typhoid  # Assuming monitoring typhoid; adjust as needed

        # Record alive individuals
        alive_uids = sim.people.alive.uids
        n_alive = np.histogram(sim.people.age[alive_uids], bins=self.age_bins)[0] * self.scaling

        if self.aggregate_sex:
            self.stocks.f_b_alive[self.ti, :] = n_alive
            self.stocks.m_b_alive[self.ti, :] = n_alive
        else:
            females_alive = (sim.people.female.alive).uids
            males_alive = (sim.people.male.alive).uids
            n_f_alive = np.histogram(sim.people.age[females_alive], bins=self.age_bins)[0] * self.scaling
            n_m_alive = np.histogram(sim.people.age[males_alive], bins=self.age_bins)[0] * self.scaling
            self.stocks.f_alive[self.ti, :] = n_f_alive
            self.stocks.m_alive[self.ti, :] = n_m_alive

        # Record disease states
        for attrname, specs in self.to_record.items():
            attrpath = specs["path"]
            vals = tyu.get_attr_vals(sim, attrpath, attrname)
            if attrname.startswith("ti_"):
                # New cases at this timestep
                f_uids = ((vals == sim.ti) & sim.people.female.alive).uids
                m_uids = ((vals == sim.ti) & sim.people.male.alive).uids
            else:
                # Current cases
                f_uids = (vals & sim.people.female.alive).uids
                m_uids = (vals & sim.people.male.alive).uids

            n_f = np.histogram(sim.people.age[f_uids], bins=self.age_bins)[0] * self.scaling
            n_m = np.histogram(sim.people.age[m_uids], bins=self.age_bins)[0] * self.scaling

            stockname = self.attrname_to_stockname[attrname]
            self.record(n_f, n_m, stockname)
        return

    def _record_fm(self, f_vals, m_vals, stock_name):
        """
        Record female and male values for a specific stock.

        Args:
            f_vals (array): Female values to record.
            m_vals (array): Male values to record.
            stock_name (str): The name of the stock being recorded.
        """
        self.stocks[f"f_{stock_name}"][self.ti, :] = f_vals
        self.stocks[f"m_{stock_name}"][self.ti, :] = m_vals
        return

    def _record_b(self, b_vals, stock_name):
        """
        Record combined (both sexes) values for a specific stock.

        Args:
            b_vals (array): Combined values to record.
            stock_name (str): The name of the stock being recorded.
        """
        self.stocks[f"b_{stock_name}"][self.ti, :] = b_vals
        return

    def finalize(self, sim):
        """
        Finalize the results after the simulation ends.

        Args:
            sim (Sim): The simulation instance.
        """
        super().finalize(sim)
        self.finalize_results()
        return

    def finalize_results(self):
        """
        Aggregate and finalize the recorded results.
        """
        for stock_name in self.stocks:
            if self.agg_func is not None:
                self.results[stock_name][:] = self.agg_func(self.stocks[stock_name][:], axis=0)
            else:
                self.results[stock_name][:] = self.stocks[stock_name][:]
        self.results["yearvec"][:] = self.yearvec
        super().finalize_results()
        return

    def to_df(self):
        """
        Transform recorded histograms into a pandas DataFrame.

        Returns:
            pd.DataFrame: A DataFrame containing age, sex, year, and count data.
        """
        dfs = []
        for res_name, res_value in self.results.items():
            if res_name == "yearvec":
                continue
            for ab_idx in range(self.nags):
                if self.aggregate_sex:
                    data = {
                        "label": res_name,
                        "x": res_value[:, ab_idx],
                        "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                        "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                        "age_bin_label": self.age_bin_labels[ab_idx],
                        "year": self.yearvec
                    }
                else:
                    sex = res_name.split('_')[0]
                    attr = '_'.join(res_name.split('_')[1:])
                    data = {
                        "label": f"{sex}_{attr}",
                        "x": res_value[:, ab_idx],
                        "age_bin_lb": self.age_bins[ab_idx],    # Lower bound
                        "age_bin_ub": self.age_bins[ab_idx+1],  # Upper bound
                        "age_bin_label": self.age_bin_labels[ab_idx],
                        "year": self.yearvec
                    }
                dfs.append(pd.DataFrame(data))
        df = pd.concat(dfs, axis=0).reset_index(drop=True)
        return df

    def plot(self, key=None, t_index=None, fig=None, style='fancy', fig_kw=None, plot_kw=None):
        """
        Plot the recorded histograms by age and sex.

        Args:
            key (str or list, optional): The specific keys to plot. If None, plots all.
            t_index (int or list, optional): Specific time indices to highlight on the plots.
            fig (Figure, optional): A matplotlib figure to plot on. If None, creates a new figure.
            style (str, optional): The matplotlib style to use for the plots (default: 'fancy').
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the bar plots.

        Returns:
            Figure: The matplotlib figure object containing the plots.
        """
        # Filter results based on the key
        flat = self.results.flatten()
        flat.pop('yearvec')
        if key is not None:
            if isinstance(key, str):
                flat = {k: v for k, v in flat.items() if k.startswith(key)}
            else:
                flat = {k: v for k, v in flat.items() if k in key}

        # Determine which time indices to highlight
        if t_index is None:
            t_index = np.linspace(0, self.ntpts-1, min(self.ntpts, 5), dtype=int)
        elif isinstance(t_index, int):
            t_index = [t_index]
        elif isinstance(t_index, list):
            t_index = t_index
        else:
            raise TypeError("t_index must be an int or a list of ints.")

        # Set up the figure
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **sc.mergedicts({'figsize': (12, 8)}, fig_kw))
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Plot each histogram
            for ax, (key, res) in zip(axs, flat.items()):
                for ti in t_index:
                    counts = res[ti, :]
                    age_centers = self.age_bin_centers
                    ax.bar(age_centers, counts, width=np.diff(self.age_bins), align='center', alpha=0.5,
                           label=f"t={self.yearvec[ti]:.1f}")
                ax.set_title(key)
                ax.set_xlabel('Age')
                ax.set_ylabel('Count')
                ax.legend()
                ax.grid(True)

        sc.figlayout(fig=fig)
        return fig


class states_consistency_monitor(Monitor):
    """
    Analyzer to track state consistency across the simulation.

    Ensures that mutually exclusive states remain exclusive and that states are collectively exhaustive.
    This is primarily used for debugging purposes to ensure the integrity of state transitions.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(period=None, *args, **kwargs)  # Always check every timestep
        self.name = 'states_consistency_monitor'
        self.success = True
        return

    def record(self, sim):
        """
        Check state consistency at the current timestep.

        Args:
            sim (Sim): The simulation instance.
        """
        typ = sim.diseases.typhoid  # Assuming monitoring typhoid; adjust as needed

        # Mutually exclusive states
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            ss.warn('States are not mutually exclusive: unexposed, susceptible, prepatent, acute, subclinical, chronic, recovered')
            self.success = False

        if not mut_exc_2:
            ss.warn('States are not mutually exclusive: asymptomatic, symptomatic')
            self.success = False

        if not mut_exc_3:
            ss.warn('States are not mutually exclusive: susceptible, infected')
            self.success = False

        if not mut_exc_4:
            ss.warn('States are not mutually exclusive: unexposed, infected')
            self.success = False

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            ss.warn('States are not collectively exhaustive.')
            self.success = False

        return


class Sim(ss.Base):
    """
    The Sim object

    All Starsim simulations run via the Sim class. It is responsible for initializing
    and running all modules and generating results.

    Defaults to using the SIR model with a random network, but these can be configured.

    **Examples**::

        sim = ss.Sim(diseases='sir', networks='random')  # Simplest Starsim sim; equivalent to ss.demo()
        sim = ss.Sim(diseases=ss.SIR(), networks=ss.RandomNet())  # Equivalent using objects instead of strings
        sim = ss.Sim(diseases=['sir', ss.SIS()], networks=['random', 'mf'])  # Example using list inputs; can mix and match types
    """
    def __init__(self, pars=None, label=None, people=None, demographics=None, diseases=None, networks=None,
                 interventions=None, analyzers=None, connectors=None, copy_inputs=True, data=None, **kwargs):
        self.pars = ss.make_pars()  # Make default parameters
        args = dict(label=label, people=people, demographics=demographics, diseases=diseases, networks=networks,
                    interventions=interventions, analyzers=analyzers, connectors=connectors)
        args = {key:val for key,val in args.items() if val is not None}  # Remove None inputs

        input_pars = sc.mergedicts(pars, args, kwargs, _copy=copy_inputs)
        self.pars.update(input_pars)  # Update the parameters

        # Set attributes; see also sim.init() for more
        self.version = ss.__version__  # The Starsim version
        self.metadata = sc.metadata(version=self.version, pipfreeze=False)
        self.dists = ss.Dists(obj=self)  # Initialize the random number generator container
        self.loop = ss.Loop(self)  # Initialize the integration loop
        self.results = ss.Results(module='sim')  # For storing results
        self.data = data  # For storing input data
        self.initialized = False  # Whether initialization is complete
        self.complete = False  # Whether a simulation has completed running
        self.results_ready = False  # Whether results are ready
        self.summary = None  # For storing a summary of the results
        self.filename = None  # Store the filename, if saved
        self.elapsed = None  # The time required to run
        return

    def __getitem__(self, key):
        """ Allow dict-like access, e.g. sim['diseases'] """
        return getattr(self, key)

    def __setitem__(self, key, value):
        """ Allow dict-like access, e.g. sim['created'] = sc.now() """
        return setattr(self, key, value)

    def __repr__(self):
        """ Show a quick version of the sim """
        try:
            labelstr = f'{self.label}; ' if self.label else ''
            n = int(self.pars.n_agents)
            timestr = f'{self.pars.start}—{self.pars.stop}'

            moddict = {}
            for modkey, ssmoddict in ss.module_map().items():
                modlist = self.pars.get(modkey, {})
                if isinstance(modlist, list) and len(modlist):
                    moddict[modkey] = sc.strjoin([mod.name for mod in modlist])
                elif isinstance(modlist, str) and len(modlist):
                    moddict[modkey] = modlist

            if len(moddict):
                modulestr = '; '.join([f'{k}: {v}' for k, v in moddict.items()])
            else:
                modulestr = ''

            if not self.initialized:
                modulestr += '; not initialized'

            string = f'Sim({labelstr}n={n:n}; {timestr}{modulestr})'
        except Exception as E:
            ss.warn(f'Error displaying custom sim repr, falling back to default: {E}')
            string = sc.prepr(self, vals=False)
        return string

    def init(self, force=False, **kwargs):
        """
        Perform all initializations for the sim

        Args:
            force (bool): whether to overwrite sim attributes even if they already exist
            kwargs (dict): additional keyword arguments passed to ss.People()
        """
        # Validation and initialization -- this is "pre"
        ss.set_seed(self.pars.rand_seed)  # Reset the seed before the population is created

        self.pars.validate()  # Validate parameters
        self.init_time()  # Initialize time
        self.init_people(**kwargs)  # Initialize the people
        self.init_sim_attrs(force=force)  # Move initialized modules to the sim
        self.init_mods_pre()  # Initialize all modules with the sim

        self.init_dists()  # Initialize distributions
        self.init_people_vals()  # Initialize the values in all the states and networks
        self.init_mod_vals()  # Initialize the module values
        self.init_results()  # Initialize the results
        self.init_data()  # Initialize the data

        self.loop.init()  # Initialize the integration loop
        self.timer = sc.timer()  # Store a timer for keeping track of how long the run takes
        self.verbose = self.pars.verbose  # Store a run-specific value of verbose

        # It's initialized
        self.initialized = True
        return self

    def init_time(self):
        """
        Initialize time indexing based on parameters.
        """
        self.t = ss.Time(pars=self.pars, name='sim', sim=True)
        self.results.timevec = self.t.timevec  # Store the timevec in the results for plotting
        return

    def init_people(self, verbose=None, **kwargs):
        """
        Initialize people within the sim.
        Sometimes the people are provided, in which case this just adds a few sim properties to them.
        Other times people are not provided and this method makes them.

        Args:
            verbose (int, optional): Detail to print.
            **kwargs (dict): Additional keyword arguments passed to ss.make_people().
        """
        if self.pars.people is not None:
            people = self.pars.people
        else:
            people = ss.People(n_agents=self.pars.n_agents, **kwargs)
        people.link_sim(self)
        self.people = people
        return self.people

    def init_sim_attrs(self, force=False):
        """
        Move initialized modules to the sim.

        Args:
            force (bool): Whether to overwrite sim attributes even if they already exist.
        """
        keys = ['label', 'demographics', 'networks', 'diseases', 'interventions', 'analyzers', 'connectors']
        for key in keys:
            orig = getattr(self, key, None)
            if not force and orig is not None:
                if key != 'label':  # Don't worry about overwriting the label
                    warnmsg = f'Skipping key "{key}" in parameters since already present in sim and force=False'
                    ss.warn(warnmsg)
            else:
                setattr(self, key, self.pars.pop(key))
        return

    def init_mods_pre(self):
        """
        Initialize all the modules with the sim.
        """
        for mod in self.modules:
            mod.init_pre(self)
        return

    def init_dists(self):
        """
        Initialize the distributions.
        """
        # Initialize all distributions now that everything else is in place
        self.dists.init(obj=self, base_seed=self.pars.rand_seed, force=True)

        # Copy relevant dists to each module
        for mod in self.modules:
            self.dists.copy_to_module(mod)
        return

    def init_people_vals(self):
        """
        Initialize the People states with actual values.
        """
        self.people.init_vals()
        return

    def init_mod_vals(self):
        """
        Initialize values in other modules, including networks and time parameters.
        """
        for mod in self.modules:
            mod.init_post()
        return

    def reset_time_pars(self, force=True):
        """
        Reset the time parameters in the modules; used for imposing the sim's timestep on the modules.

        Args:
            force (bool): Whether to force the reset even if the time parameters are already set.
        """
        for mod in self.modules:
            mod.init_time_pars(force=force)
        return

    def run_one_step(self, verbose=None):
        """
        Run a single sim step; only used for debugging purposes.

        Args:
            verbose (float, optional): Verbosity level for this step.
        """
        self.loop.run_one_step(verbose=verbose)
        return

    def start_step(self):
        """
        Start the step -- only print progress; all actual changes happen in the modules.
        """
        # In the updated starsim, this method is managed by the Loop object.
        # Thus, we don't need to implement it here.
        pass

    def finish_step(self):
        """
        Finish the simulation timestep.
        """
        # In the updated starsim, this method is managed by the Loop object.
        # Thus, we don't need to implement it here.
        pass

    def run(self, until=None, verbose=None):
        """
        Run the model until a specified timestep.

        Args:
            until (int, optional): The timestep to run until. If None, runs to the end.
            verbose (float, optional): The level of verbosity for the run.
        """
        if not self.initialized:
            self.init()
        
        # Update verbosity if specified
        if verbose is not None:
            self.verbose = verbose

        # Start the timer
        self.timer.start()

        # Run the simulation loop
        self.loop.run(until=until)

        # Check if the simulation is complete
        if self.loop.index == len(self.loop.plan):
            self.complete = True

        # Finalize the simulation
        if self.complete:
            self.finalize()
            sc.printv(f'Run finished after {self.elapsed:0.2f} s.\n', 1, self.verbose)

        return self

    def finalize(self):
        """
        Finalize the simulation by aggregating results and generating summaries.
        """
        # Scale the results
        for reskey, res in self.results.items():
            if isinstance(res, ss.Result) and res.scale:
                self.results[reskey] = self.results[reskey] * self.pars.pop_scale

        self.results_ready = True  # Results are ready to use

        # Finalize each module
        for mod in self.modules:
            mod.finalize()

        # Generate the summary and finish up
        self.summarize()  # Create summary
        self.elapsed = self.timer.toc(output=True)  # Record elapsed time
        return

    def summarize(self, how='default'):
        """
        Provide a quick summary of the sim.

        Args:
            how (str): How to summarize: can be 'mean', 'median', 'last', or a mapping of result keys to those.
                        Defaults to {'n_': 'mean', 'new_': 'mean', 'cum_': 'last', '': 'mean'}.
        """
        def get_func(key, how, default='mean'):
            """
            Find the right function by matching the "how" key with the result key.

            For example, hkey="cum_" will match result key "cum_infections".
            """
            func = None
            for hkey, hfunc in sc.promotetolist(how).items():
                if key.startswith(hkey):
                    func = hfunc
            if func is None:
                func = default
            return func

        def get_result(res, func):
            """ Apply the function to the result """
            if func == 'mean':
                return res.mean()
            elif func == 'median':
                return res.median()
            elif func == 'last':
                return res[-1]
            elif func == 'sum':
                return res.sum()
            elif callable(func):
                return func(res)
            else:
                raise Exception(f'"{func}" is not a valid function')

        # Convert "how" from a string to a dict
        if how == 'default':
            how = {'n_': 'mean', 'new_': 'mean', 'cum_': 'last', '': 'mean'}
        elif isinstance(how, str):
            how = {'': how}  # Match everything

        # Create the summary
        summary = sc.objdict()
        flat = self.results.flatten(sep='_')
        for key, res in flat.items():
            func = get_func(key, how)
            try:
                entry = get_result(res, func)
            except Exception as E:
                entry = f'N/A {E}'
            summary[key] = entry
        self.summary = summary
        return summary

    def plot(self, key=None, t_index=None, fig=None, style='fancy',
             show_data=True, show_skipped=False, show_module=26, show_label=False,
             fig_kw=None, plot_kw=None, scatter_kw=None):
        """
        Plot all results in the Sim object after the simulation has run.

        Args:
            key (str or list, optional): The specific keys to plot. If None, plots all.
            t_index (int or list, optional): Specific time indices to highlight on the plots.
            fig (Figure, optional): A matplotlib figure to plot on. If None, creates a new figure.
            style (str, optional): The matplotlib style to use for the plots (default: 'fancy').
            show_data (bool, optional): Whether to plot the empirical data, if available.
            show_skipped (bool, optional): Whether to include results marked as skipped.
            show_module (int or bool, optional): Whether to show the module as part of the plot title.
                                               If an int, shows the module name when its length is below this value.
                                               If True, shows all module names. If -1, uses newline for separation.
            show_label (bool, optional): If True, sets the figure's suptitle to the sim's label.
            fig_kw (dict, optional): Additional keyword arguments for the figure.
            plot_kw (dict, optional): Additional keyword arguments for the bar plots.
            scatter_kw (dict, optional): Additional keyword arguments for the scatter plots.

        Returns:
            Figure: The matplotlib figure object containing the plots.
        """
        # Check if results are ready
        self.check_results_ready('Please run the sim before plotting')

        # Filter results based on the key
        flat = self.results.flatten(sep='_')
        flat.pop('yearvec', None)
        if key is not None:
            if isinstance(key, str):
                flat = {k: v for k, v in flat.items() if k.startswith(key)}
            else:
                flat = {k: v for k, v in flat.items() if k in key}

        # Determine which time indices to highlight
        if t_index is None:
            t_index = np.linspace(0, self.ntpts-1, min(self.ntpts, 5), dtype=int)
        elif isinstance(t_index, int):
            t_index = [t_index]
        elif isinstance(t_index, list):
            t_index = t_index
        else:
            raise TypeError("t_index must be an int or a list of ints.")

        # Set up the figure
        with sc.options.with_style(style):
            if fig is None:
                fig, axs = sc.getrowscols(len(flat), make=True, **sc.mergedicts({'figsize': (12, 8)}, fig_kw))
                if isinstance(axs, np.ndarray):
                    axs = axs.flatten()
            else:
                axs = fig.axes
            if not sc.isiterable(axs):
                axs = [axs]

            # Plot each histogram
            for ax, (key, res) in zip(axs, flat.items()):
                for ti in t_index:
                    counts = res[ti, :]
                    age_centers = self.age_bin_centers
                    ax.bar(age_centers, counts, width=np.diff(self.age_bins), align='center', alpha=0.5,
                           label=f"t={self.yearvec[ti]:.1f}")
                ax.set_title(key)
                ax.set_xlabel('Age')
                ax.set_ylabel('Count')
                ax.legend()
                ax.grid(True)

        # Optionally add a super title
        if show_label and self.label:
            fig.suptitle(self.label, weight='bold', fontsize=14)

        sc.figlayout(fig=fig)
        return fig


def demo(run=True, plot=True, summary=True, show=True, **kwargs):
    """
    Create a simple demo simulation for Starsim.

    Defaults to using the SIR model with a random network, but these can be configured.

    Args:
        run (bool, optional): Whether to run the simulation immediately (default: True).
        plot (bool, optional): Whether to plot the results after running (default: True).
        summary (bool, optional): Whether to print a summary of the results after running (default: True).
        show (bool, optional): Whether to display the plots immediately (default: True).
        **kwargs: Additional keyword arguments passed to ss.Sim().

    **Examples**::

        sim = ss.demo()  # Run, plot, and show results
        sim = ss.demo(diseases='hiv', networks='mf')  # Run with different defaults
    """
    # Create the simulation with default parameters
    sim = ss.Sim(name='demo', **kwargs)

    if run:
        sim.run()

    if plot:
        sim.plot()
        if show:
            plt.show()

    if summary:
        sim.summarize()
        print(sim.summary)

    return sim


def diff_sims(sim1, sim2, skip_key_diffs=False, skip=None, full=False, output=False, die=False):
    """
    Compute the difference of the summaries of two simulations, and print any
    values which differ.

    Args:
        sim1 (Sim or dict): The first simulation or its summary dictionary.
        sim2 (Sim or dict): The second simulation or its summary dictionary.
        skip_key_diffs (bool, optional): Whether to skip reporting key differences (default: False).
        skip (list, optional): List of keys to skip in the comparison (default: None).
        full (bool, optional): If True, include detailed differences (default: False).
        output (bool, optional): If True, return the difference as a data structure instead of printing (default: False).
        die (bool, optional): If True, raise an exception when differences are found (default: False).

    Returns:
        bool or pd.DataFrame: False if sims do not match, True if they match.
                               If output=True, returns a DataFrame of differences.
    """
    '''
    Compare two simulations to determine if they match in their summaries.

    Args:
        sim1 (Sim or dict): The first simulation instance or its summary dictionary.
        sim2 (Sim or dict): The second simulation instance or its summary dictionary.
        skip_key_diffs (bool, optional): Whether to skip reporting key differences (default: False).
        skip (list, optional): List of keys to skip in the comparison (default: None).
        full (bool, optional): If True, return detailed differences instead of a simple pass/fail (default: False).
        output (bool, optional): If True, return the difference as a data structure instead of printing (default: False).
        die (bool, optional): If True, raise an exception when differences are found (default: False).

    Returns:
        bool or pd.DataFrame: True if simulations match, False otherwise.
                               If output=True, returns a DataFrame of differences.
    '''

    # Convert to dict if Sim instances
    if isinstance(sim1, ss.Sim):
        sim1 = sim1.summarize()
    if isinstance(sim2, ss.Sim):
        sim2 = sim2.summarize()

    # Convert to object dictionaries
    sim1 = sc.objdict(sim1)
    sim2 = sc.objdict(sim2)

    # Get the keys for each simulation
    sim1_keys = set(sim1.keys())
    sim2_keys = set(sim2.keys())

    # Identify missing and extra keys
    missing = list(sim1_keys - sim2_keys)
    extra = list(sim2_keys - sim1_keys)
    keymatchmsg = ''

    if missing:
        keymatchmsg += f'  Missing sim1 keys: {missing}\n'
    if extra:
        keymatchmsg += f'  Extra sim2 keys: {extra}\n'

    if not skip_key_diffs:
        if keymatchmsg:
            if die:
                raise ValueError(keymatchmsg)
            else:
                sc.printv(keymatchmsg, 1, verbose=True)

    # Identify common keys to compare
    common_keys = sim1_keys & sim2_keys
    if skip is not None:
        skip = set(skip)
        common_keys = common_keys - skip

    # Compare each common key
    mismatches = {}
    for key in common_keys:
        val1 = sim1[key]
        val2 = sim2[key]
        if isinstance(val1, (int, float, np.number)):
            if not np.isclose(val1, val2, atol=1e-8, rtol=1e-5):
                mismatches[key] = {'sim1': val1, 'sim2': val2}
        elif isinstance(val1, np.ndarray):
            if not np.array_equal(val1, val2):
                mismatches[key] = {'sim1': val1.tolist(), 'sim2': val2.tolist()}
        elif isinstance(val1, pd.Series):
            if not val1.equals(val2):
                mismatches[key] = {'sim1': val1.tolist(), 'sim2': val2.tolist()}
        elif isinstance(val1, pd.DataFrame):
            if not val1.equals(val2):
                mismatches[key] = {'sim1': val1.to_dict(), 'sim2': val2.to_dict()}
        else:
            if val1 != val2:
                mismatches[key] = {'sim1': val1, 'sim2': val2}

    # Create a DataFrame of mismatches if needed
    df = sc.dataframe()
    if len(mismatches):
        valmatchmsg = '\nThe following values differ between the two simulations:\n' if not full else ''
        for key, d in mismatches.items():
            df.at[key, 'sim1'] = d['sim1']
            df.at[key, 'sim2'] = d['sim2']
            if full:
                df.at[key, 'difference'] = d['sim2'] - d['sim1']

        if full:
            if not output:
                sc.printv(sc.spaced("Differences found:"), 1, verbose=True)
                sc.printv(df, 1, verbose=True)
            else:
                return df
        else:
            if not output:
                sc.printv("Differences found.", 1, verbose=True)
            return False

    # If no mismatches
    if not full:
        if not output:
            sc.printv("Simulations match.", 1, verbose=True)
        return True
    else:
        return df


def check_sims_match(*args, full=False):
    """
    Shortcut to using ss.diff_sims() to check if multiple sims match.

    Args:
        *args (Sim): A list of 2 or more sim instances to compare.
        full (bool): If True, return a DataFrame of differences instead of a simple pass/fail.

    **Example**::

        s1 = ss.Sim(diseases='sir', networks='random').run()
        s2 = ss.Sim(pars=dict(diseases='sir', networks='random')).run()
        s3 = ss.Sim(diseases=ss.SIR(), networks=ss.RandomNet()).run()
        assert ss.check_sims_match(s1, s2, s3)
    """
    """
    Shortcut to using ss.diff_sims() to check if multiple sims match

    Args:
        *args (list): a list of 2 or more sims to compare
        full (bool): if True, return whether each sim matches the first

    **Example**::

        s1 = ss.Sim(diseases='sir', networks='random')
        s2 = ss.Sim(pars=dict(diseases='sir', networks='random'))
        s3 = ss.Sim(diseases=ss.SIR(), networks=ss.RandomNet())
        assert ss.check_sims_match(s1, s2, s3)
    """
    if len(args) < 2:
        errormsg = 'Must compare at least 2 sims'
        raise ValueError(errormsg)
    base = args[0]
    matches = []
    for other in args[1:]:
        diff = diff_sims(base, other, full=False, output=False, die=False)
        matches.append(not(diff))  # Return the opposite of the diff
    if full:
        return matches
    else:
        return all(matches)
