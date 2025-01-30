
"""
Classes that supporte introducing 'pre-defined'
spatiotemporal profiles as parameters. These patterns
can be based on a callable or on data.

"""

import numpy as np
import numexpr as ne
import matplotlib.pyplot as plt

import sciris as sc
import starsim as ss

import typhoidsim.defaults as tyd

__all__ = ["Pattern", "StateVariable"]


class Pattern(ss.Base):
    """
    Base class for evaluating a function as a function of an independent
    variable like age or time, or 'agent-space'. Based on starsim's Distribution class
    can be expanded in functionality.

    Args:
        equation (str): required; a simple string the defines the pattern
            as a function of var
        pattern_name (str): the name for this class of pattern (e.g. "temporal")
        name (str): the name for this particular pattern (e.g. "seasonal_modulation_exposure")
        sim (Sim): usually determined on initialization; the sim to use as input to callable parameters
        module (Module): usually determined on initialization; the module to use as input to callable parameters
        kwargs (dict): parameters of the patter

    **Examples**::
        pattern = typ.Pattern("a + var * b",
                              pars={'a':2, 'b': 0})
        res = pattern(var)
    """

    def __init__(
        self,
        equation,
        pattern_name: str = None,
        name=None,
        sim=None,
        module=None,
        debug=False,
        pars=None,
        **kwargs,
    ):
        super().__init__()
        self.equation = equation
        self.pattern_name = pattern_name
        self.name = name
+        self.define_pars(pars=pars, **kwargs)
         self.module = module
         self.sim = sim
         self.debug = debug
-        self.pars = sc.dictobj(kwargs)  # The user-defined kwargs
         self._pars = None  # Validated and transformed (if necessary) parameters

         # History and random state
         self.trace = None  # The path of this object within the parent
         self.ready = True
         self.initialized = False
-        self.initialize()
+        self.init()
         return

     def __repr__(self):
         """Custom display to show state of object"""
         tracestr = "<no trace>" if self.trace is None else f"{self.trace}"
         classname = self.__class__.__name__
-        pttrnstr = ""
+        pttrnstr = ''
         if classname == "Pattern":
             if self.equation is not None:
                 pttrnstr = f"y={self.equation}, "
-        string = f"typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})"
+        string = f'typ.{classname}({tracestr}, {pttrnstr}pars={dict(self.pars)})'
         return string

     def __call__(self, var=None):
@@ -48,7 +56,7 @@
         pattern = None
         if var is not None:
             pattern = self.evaluate(var)
-        return pattern
+        return pattern
 
     def disp(self):
         """Return full display of object"""
@@ -66,7 +74,7 @@
         if output:
             return data
         else:
-            print(s)
+            print(s) # pragma: no cover
             return
 
     def validate_equation(self):
@@ -96,7 +104,7 @@
                 for i, arg in enumerate(args):
                     kwargs[parkeys[i]] = arg
         if kwargs:
-            self.pars.update(kwargs)
+            self.update_pars(kwargs)
             # self.process_pars(call=False)
         return
 
@@ -105,7 +113,7 @@
         if (
             self.initialized is True and not force
         ):  # Don't warn if we have a partially initialized class
-            msg = (
+            msg = ( # pragma: no cover
                 f"Pattern {self} is already initialized, use force=True if intentional"
             )
             ss.warn(msg)
@@ -114,7 +122,7 @@
         self.link_sim(sim)
         self.link_module(module)
         # self.process_pars(call=False)
-        self.ready = True
+        self.ready = True # pragma: no cover
         self.initialized = True
         return self
 
@@ -138,7 +146,7 @@
         The argument ``var`` can represent time, or age. It can be be a
         single number, a numpy.ndarray or pandas series???
         """
-        self._pars = sc.cp(self.pars['pars'])
+        self._pars = sc.cp(self.pars)
         self._pars['var'] = var
         return ne.evaluate(self.equation, local_dict=self._pars)
 
@@ -150,7 +158,7 @@
         """
         if step is None:
             step = float(vmax - vmin) / tyd.default_plot_granularity
-
+        
         var = np.arange(vmin, vmax + step, step)
         var = var[np.newaxis, :]

@@ -159,7 +167,7 @@
 
     def plot(self, data_kw=None, fig_kw=None, var_name=None):
         """Plot the pattern"""
-        pl.figure(**sc.mergedicts(fig_kw))
+        plt.figure(**sc.mergedicts(fig_kw))
         x, y = self.generate_data(**sc.mergedicts(data_kw))
         pl.plot(x, y)
         pl.title(str(self))
@@ -173,11 +181,11 @@
     This class is identical to Results, but named to something more generic,
     so it can be used in different parts of the code and still make sense
     from a code-readability perspective. The concept of Results
-    does not necessarily align with the internal-state of a model.
+    does not necessarily align with the internal state of a model.
     A results array may have outputs that are a transformed version of the
     internal 'state variables' and as such ideally we don't want them to be used
     directly. A Results arrary *can* also map one-to-one to one of the internal
-    state variables, but this is not always guaranteed.
+    state variables, but this is not always guaranteed.
 
     This is a structure that holds an internal state of our system (ie, module)
     prior to any transformations for output.
@@ -185,10 +193,11 @@
 
     def __new__(cls, module=None, name=None, shape=None, dtype=None, scale=None):
         arr = np.zeros(shape=shape, dtype=dtype).view(cls)
-        arr.name = name
-        arr.module = module
-        arr.scale = scale
+        arr.name   = name
+        arr.module = module
+        arr.scale  = scale
         return arr
+
 
     def __repr__(self):
         modulestr = f"{self.module}." if (self.module is not None) else ""
@@ -205,7 +214,7 @@
         self.module = getattr(obj, "module", None)
         self.scale = getattr(obj, "scale", None)
         return
-
+    
     def __array_wrap__(self, obj, **kwargs):
         if obj.shape == ():
             return obj[()]
@@ -213,9 +222,10 @@
             return super().__array_wrap__(obj, **kwargs)
 
     def to_df(self):
-        return sc.dataframe({self.name: self})
-
-
+       return sc.dataframe({self.name: self})
+
+
+
 class StateVariables(ss.ndict):
 
     def __init__(self, module, strict=True, *args, **kwargs):
@@ -240,8 +250,8 @@
         return
 
     def to_df(self):
-        pass
-
+        return
+    
     def __repr__(self, *args, **kwargs):
         return super().__repr__(*args, **kwargs)
 
