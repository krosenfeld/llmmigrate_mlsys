###############################################################################
# Refactored code for compatibility with the modern Parcels library.
# The overall style, functionality, and structure are maintained.
#
# Note: This code assumes that you have access to a Parcels version that
# provides "AdvectionAnalytical" (e.g. from the Parcels examples or similar).
# If your Parcels version does not include "AdvectionAnalytical", you may need
# to define (or replace) that Kernel accordingly.
###############################################################################

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
# Ensure that AdvectionAnalytical is available. If not, you may need to define it or replace it.
from parcels import AdvectionRK4, AdvectionAnalytical, FieldSet, ParticleSet, JITParticle, ScipyParticle

###############################################################################
# 1) Radial Rotation FieldSet
###############################################################################
def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Creates a FieldSet describing a radial rotation flow.

    Parameters
    ----------
    xdim : int
        Number of grid points in the zonal direction (default 201)
    ydim : int
        Number of grid points in the meridional direction (default 201)

    Returns
    -------
    parcels.FieldSet
        A FieldSet object with fields U, V, and R on a 'flat' mesh.
    """
    # Coordinates of the test fieldset (on a C-grid in meters)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays for velocity and radius
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # Angular velocity (one full rotation per day)
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Fill in data arrays
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            # V at U-grid offset:
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            # U at V-grid offset:
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


###############################################################################
# 2) Double Gyre FieldSet
###############################################################################
def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Creates a FieldSet for the Double Gyre flow, after Froyland & Padberg (2009).

    Parameters
    ----------
    times : array-like
        1D array of time points at which the flow is defined.
    xdim, ydim : int
        Number of grid points in the zonal (xdim) and meridional (ydim) directions.

    Returns
    -------
    parcels.FieldSet
        A FieldSet object with fields U, V on a 'flat' mesh.
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = (
                    delta * np.sin(omega * time) * x1**2
                    + (1 - 2 * delta * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2 * delta * np.sin(omega * time) * x1
                        + 1
                        - 2 * delta * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    # If there is only one time point, allow time extrapolation so that
    # the user can still run with dt>0
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


###############################################################################
# 3) Bickley Jet FieldSet
###############################################################################
def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Creates a FieldSet for the Bickley Jet as described in Hadjighasem et al (2017).

    Parameters
    ----------
    times : array-like
        1D array of time points at which the flow is defined.
    xdim, ydim : int
        Dimensions in the zonal and meridional directions.

    Returns
    -------
    parcels.FieldSet
        A FieldSet with fields U, V, P on a 'flat' mesh.
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]

                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                # velocity fields
                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


###############################################################################
# 4) Auxiliary Kernel and Particle class
###############################################################################
def UpdateR(particle, fieldset, time):
    """
    Kernel function that updates the particle.radius by sampling the
    'R' field from the fieldset at the current particle location.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


# Define the radius_start variable as an initial sampling of fieldset.R
# by using the Parcels 'initial=...' mechanism.
class MyParticle(ScipyParticle):
    """
    A custom Particle subclass that adds radius and radius_start variables.
    """
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable(
        "radius_start",
        dtype=np.float32,
        # This assigns an initial value from the 'R' field:
        initial=lambda p: p.fieldset.R[p.time, p.depth, p.lat, p.lon],
    )


def ZonalBC(particle, fieldset, time):
    """
    Kernel function implementing a periodic boundary condition in the zonal direction
    by shifting the longitude of the particle if it goes out of the [halo_west, halo_east] range.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


###############################################################################
# 5) Main execution function
###############################################################################
def main(args=None):
    """
    Main function that sets up the fieldsets, creates ParticleSets, runs simulations,
    and plots the final positions of the particles for comparison.
    """
    # Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    # Create a ParticleSet using the custom MyParticle class
    # and place a single particle at (lon=0, lat=4000)
    pset = ParticleSet(fieldset=fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=0)

    # Execute the kernel that updates radius + the AdvectionAnalytical kernel (assumed to exist in Parcels)
    pset.execute(
        pset.Kernel(UpdateR) + AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run   {pset.radius[0]}")
    print(f"Change in Particle radius      {pset.radius[0] - pset.radius_start[0]}")

    ############################################################################
    # Double Gyre example
    ############################################################################
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create a 2D mesh of initial positions
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # AdvectionAnalytical kernel
    psetAA = ParticleSet(fieldsetDG, pclass=ScipyParticle, lon=X, lat=Y)
    psetAA.execute(AdvectionAnalytical, dt=np.inf, runtime=3)

    # AdvectionRK4 kernel
    psetRK4 = ParticleSet(fieldsetDG, pclass=JITParticle, lon=X, lat=Y)
    psetRK4.execute(AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: Final particle positions")
    plt.show()

    ############################################################################
    # Bickley Jet example
    ############################################################################
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add periodic halo in the zonal (longitude) direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Create new initial particles
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    psetAA = ParticleSet(fieldsetBJ, pclass=ScipyParticle, lon=X, lat=Y, time=0)
    psetAA.execute(
        AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    psetRK4 = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: Final particle positions")
    plt.show()


###############################################################################
# 6) Script entry point
###############################################################################
if __name__ == "__main__":
    main()