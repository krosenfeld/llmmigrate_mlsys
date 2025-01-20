
# # Analytical advection

from parcels import FieldSet, ParticleSet, ScipyParticle, JITParticle, Variable
from parcels import AdvectionAnalytical, AdvectionRK4
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt


# ## Radial rotation example


def radialrotation_fieldset(xdim=201, ydim=201):
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000  # domain size
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays R (radius), U (zonal velocity) and V (meridional velocity)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    omega = 2 * np.pi / delta(days=1).total_seconds()
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
+
            U[j, i] = omega * r * np.cos(phi)
+
 
     data = {"U": U, "V": V, "R": R}
     dimensions = {"lon": lon, "lat": lat}
     fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
-    fieldset.U.interp_method = "cgrid_velocity"
-    fieldset.V.interp_method = "cgrid_velocity"
+    fieldset.U.interp_method = "cgrid_velocity"  # type: ignore
+    fieldset.V.interp_method = "cgrid_velocity"  # type: ignore
     return fieldset
 
 
@@ -47,7 +47,7 @@
 
 
 class MyParticle(ScipyParticle):
-    radius = Variable("radius", dtype=np.float32, initial=0.0)
+    radius = Variable("radius", dtype=np.float32, initial=0.0)  # type: ignore
     radius_start = Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)
 
 
@@ -80,12 +80,12 @@
     A = 0.25
     delta = 0.25
     omega = 2 * np.pi
-
+    
     a, b = 2, 1  # domain size
     lon = np.linspace(0, a, xdim, dtype=np.float32)
     lat = np.linspace(0, b, ydim, dtype=np.float32)
     dx, dy = lon[2] - lon[1], lat[2] - lat[1]
-
+    
     U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
     V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
 
@@ -109,14 +109,14 @@
                     )
                 )
 
-    data = {"U": U, "V": V}
+    data = {"U": U, "V": V}  # type: ignore
     dimensions = {"lon": lon, "lat": lat, "time": times}
     allow_time_extrapolation = True if len(times) == 1 else False
     fieldset = FieldSet.from_data(
         data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
     )
-    fieldset.U.interp_method = "cgrid_velocity"
-    fieldset.V.interp_method = "cgrid_velocity"
+    fieldset.U.interp_method = "cgrid_velocity"  # type: ignore
+    fieldset.V.interp_method = "cgrid_velocity"  # type: ignore
     return fieldset
 
 
@@ -143,8 +143,8 @@
 #
 
 def bickleyjet_fieldset(times, xdim=51, ydim=51):
-    """Bickley Jet Field as implemented in Hadjighasem et al 2017, 10.1063/1.4982720"""
-    U0 = 0.06266
+    """Bickley Jet Field as implemented in Hadjighasem et al 2017, 10.1063/1.4982720."""
+    U0 = 0.06266  # type: ignore
     L = 1770.0
     r0 = 6371.0
     k1 = 2 * 1 / r0
@@ -157,7 +157,7 @@
     c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)
 
     a, b = np.pi * r0, 7000.0  # domain size
-    lon = np.linspace(0, a, xdim, dtype=np.float32)
+    lon = np.linspace(0, a, xdim, dtype=np.float32)  # type: ignore
     lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
     dx, dy = lon[2] - lon[1], lat[2] - lat[1]
 
@@ -183,14 +183,14 @@
                 )
                 V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x
 
-    data = {"U": U, "V": V, "P": P}
+    data = {"U": U, "V": V, "P": P}  # type: ignore
     dimensions = {"lon": lon, "lat": lat, "time": times}
     allow_time_extrapolation = True if len(times) == 1 else False
     fieldset = FieldSet.from_data(
         data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
     )
-    fieldset.U.interp_method = "cgrid_velocity"
-    fieldset.V.interp_method = "cgrid_velocity"
+    fieldset.U.interp_method = "cgrid_velocity"  # type: ignore
+    fieldset.V.interp_method = "cgrid_velocity"  # type: ignore
     return fieldset
 
 
@@ -205,7 +205,7 @@
 
 
 def ZonalBC(particle, fieldset, time):
-    if particle.lon < fieldset.halo_west:
+    if particle.lon < fieldset.halo_west:  # type: ignore
         particle.lon += fieldset.halo_east - fieldset.halo_west
     elif particle.lon > fieldset.halo_east:
         particle.lon -= fieldset.halo_east - fieldset.halo_west
@@ -215,10 +215,10 @@
 # And simulate a set of particles on this fieldset, using the `AdvectionAnalytical` kernel
 
 # %%
-X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
+X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))  # type: ignore
 
 psetAA = ParticleSet(fieldsetBJ, pclass=ScipyParticle, lon=X, lat=Y, time=0)
-
+psetAA.populate_indices()
 output = psetAA.ParticleFile(name="bickleyjetAA.zarr", outputdt=delta(hours=1))
 psetAA.execute(
     AdvectionAnalytical + psetAA.Kernel(ZonalBC),
@@ -229,7 +229,7 @@
 # Like with the double gyre above, we can also compute these trajectories with the `AdvectionRK4` kernel
 
 # %%
-psetRK4 = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y)
+psetRK4 = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y, time=0)
 psetRK4.execute(
     AdvectionRK4 + psetRK4.Kernel(ZonalBC), dt=delta(minutes=5), runtime=delta(days=1)
 )
