###############################################################################
# Refactored code for Parcels, maintaining style, functionality, and structure
###############################################################################

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a radial-rotation fieldset on an idealized C-grid in meters.
    The flow rotates around the origin once per day.
    """
    # Domain size
    a = b = 20000
    # 1D coordinate arrays
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays R (radius), U (zonal velocity) and V (meridional velocity)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(xval, yval):
        """Helper to compute radius and angle."""
        return np.sqrt(xval**2 + yval**2), np.arctan2(xval, yval)

    # Angular velocity: 1 rotation per day
    omega = 2.0 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            # For radius, use the actual grid point
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # For V (meridional velocity), shift lon by dx/2
            r, phi = calc_r_phi(lon[i] - dx / 2.0, lat[j])
            V[j, i] = -omega * r * np.sin(phi)

            # For U (zonal velocity), shift lat by dy/2
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2.0)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    # Note: transpose=False because data shape is (lat, lon), matching dimensions.
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", transpose=False
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Constructs a double-gyre fieldset, following Froyland and Padberg (2009),
    10.1016/j.physd.2009.03.002
    """
    A = 0.25
    delta = 0.25
    omega = 2.0 * np.pi

    # Domain size
    a, b = 2.0, 1.0
    # 1D coordinate arrays
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            # For the finite-difference offsets
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t in range(times.size):
                time = times[t]
                # The double-gyre streamfunction-based definition
                f = (
                    delta * np.sin(omega * time) * x1**2
                    + (1.0 - 2.0 * delta * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2.0 * delta * np.sin(omega * time) * x1
                        + 1.0
                        - 2.0 * delta * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    # If only one time, we allow extrapolation beyond it
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", transpose=False, allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field as implemented in Hadjighasem et al 2017, 10.1063/1.4982720
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1 = 2.0 * 1.0 / r0
    k2 = 2.0 * 2.0 / r0
    k3 = 2.0 * 3.0 / r0
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1.0) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size
    a, b = np.pi * r0, 7000.0
    # 1D coordinate arrays
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2.0, b / 2.0, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)  # Placeholder

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t in range(times.size):
                time = times[t]
                # Time-dependent factors
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                # The velocity and P fields
                U[t, j, i] = U0 / (np.cosh(x2 / L) ** 2) + 2.0 * U0 * np.sinh(x2 / L) / (
                    np.cosh(x2 / L) ** 3
                ) * G
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x
                # P[t, j, i] placeholder remains zero

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", transpose=False, allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel that updates the 'radius' variable in the Particle,
    based on the R field in the fieldset at this location.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom particle that stores an initial radius and a dynamic radius
    at each time step. The 'radius_start' uses the radial-rotation field R for
    initialization. The 'radius' is updated by the UpdateR kernel.
    """
    # Build a radial-rotation fieldset for initialization. Note that
    # for a truly dynamic approach, users typically don't build a fieldset
    # inside the Particle class. This is done here to preserve the style.
    fieldsetRR = radialrotation_fieldset()

    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    # Note: 'initial=fieldsetRR.R' uses that field for initialization.
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Example kernel that applies a periodic halo in the zonal (east-west) direction.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function to run simulations on the radial-rotation, double-gyre,
    and bickley-jet fields, comparing e.g. AdvectionAnalytical vs RK4 methods.
    """
    # 1) Radial rotation test
    fieldsetRR = radialrotation_fieldset()

    # Create a single particle
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0.0, lat=4e3, time=0)

    # AdvectionAnalytical is assumed to be a user-defined kernel or extension
    # that integrates the flow field analytically over dt == np.inf.
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    # Compare radius at start and end
    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run   {pset.radius[0]}")
    print(f"Change in Particle radius      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre test
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create 2D arrays of initial positions
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)

    # AdvectionAnalytical integration
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3.0,  # total time
    )

    # Compare with RK4 integration
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3.0)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: End positions after 3 time units")
    plt.show()

    # 3) Bickley Jet test
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Create a set of particles for Bickley Jet, advected with infinite dt
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0
    )

    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Compare with RK4 integration in Bickley Jet
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Plot final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: End positions after 1 day")
    plt.show()


if __name__ == "__main__":
    main()