################################################################################
# Refactored code for use with the Parcels library
#
# The refactoring preserves the functionality, style, and structure of the 
# original code. This script demonstrates:
#   1) A radial rotation flow in a C-grid setup.
#   2) A double-gyre flow field as in Froyland & Padberg (2009).
#   3) A Bickley jet flow field as in Hadjighasem et al. (2017).
#   4) Using different advection kernels, including Parcels' AdvectionAnalytical.
#   5) Periodic halo usage for zonal boundaries in a Bickley jet domain.
#
# To run, install Parcels (pip install parcels) and matplotlib.
# Then run: python this_script.py
################################################################################

import parcels
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a radial rotating flow field on a C-grid.
    The velocity field enforces a solid-body rotation about the origin.

    Parameters
    ----------
    xdim : int
        Number of grid points in the zonal direction.
    ydim : int
        Number of grid points in the meridional direction.

    Returns
    -------
    parcels.FieldSet
        FieldSet with U, V (units m/s) and R (radius, i.e., distance from origin).
    """
    # Domain size in meters (square domain).
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    # Grid spacing (only used to shift positions for C-grid).
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Create empty fields for U, V, and R (radius).
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    # Rotation period: 1 day (in seconds).
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    def calc_r_phi(ln, lt):
        """
        Compute radius and polar angle from coordinates (ln, lt).
        phi is measured from the y-axis, rotating to the x-axis with atan2(ln, lt).
        """
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # Fill in velocity fields on the C-grid and R for every grid point.
    for i in range(xdim):
        for j in range(ydim):
            r0, _phi0 = calc_r_phi(lon[i], lat[j])
            R[j, i] = r0
            # For V, sample half a cell to the west in x
            rV, phiV = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * rV * np.sin(phiV)
            # For U, sample half a cell to the south in y
            rU, phiU = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * rU * np.cos(phiU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}

    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Specify that these velocity fields are on a C-grid.
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Construct the Double Gyre flow field on a C-grid.
    Implementation adapted from Froyland & Padberg (2009).

    Parameters
    ----------
    times : np.ndarray
        Array of time instants in arbitrary units (seconds, days, etc.).
    xdim : int
        Number of grid points in the x-direction.
    ydim : int
        Number of grid points in the y-direction.

    Returns
    -------
    parcels.FieldSet
        FieldSet with U, V on a C-grid.
    """
    A = 0.25
    delta_ = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0  # Domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # 3D arrays for (time, lat, lon)
    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # f function as in standard Double Gyre definition
                f_val = delta_ * np.sin(omega * time) * x_c**2 + (1 - 2 * delta_ * np.sin(omega * time)) * x_c
                # Velocity components
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f_val) * np.cos(np.pi * y_c)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f_val)
                    * np.sin(np.pi * y_c)
                    * (2 * delta_ * np.sin(omega * time) * x_c + 1 - 2 * delta_ * np.sin(omega * time))
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    # If only one time is provided, allow time extrapolation
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data,
        dimensions,
        mesh="flat",
        allow_time_extrapolation=allow_time_extrapolation,
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Create the Bickley Jet flow on a C-grid for the times in 'times', as in:
    Hadjighasem et al. (2017), "A critical comparison of Lagrangian methods for coherent structure detection."

    Parameters
    ----------
    times : np.ndarray
        Array of time instants (units consistent with velocity definitions).
    xdim : int
        Number of grid points in the x-direction.
    ydim : int
        Number of grid points in the y-direction.

    Returns
    -------
    parcels.FieldSet
        FieldSet with U, V, P on a C-grid.
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0

    # Wavenumbers
    k1 = 2.0 * 1.0 / r0
    k2 = 2.0 * 2.0 / r0
    k3 = 2.0 * 3.0 / r0

    # Amplitudes
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3

    # Phase speeds
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size
    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # placeholder

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # Complex exponentials for wave-like time dependence
                f1 = eps1 * np.exp(-1j * k1 * c1 * time) * np.exp(1j * k1 * x_c)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time) * np.exp(1j * k2 * x_c)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time) * np.exp(1j * k3 * x_c)
                # Summation of perturbations
                G = np.real(np.sum([f1, f2, f3]))
                G_x = np.real(np.sum([1j * k1 * f1, 1j * k2 * f2, 1j * k3 * f3]))

                # Bickley Jet velocity definitions
                U[t, j, i] = U0 / (np.cosh(y_c / L) ** 2) + 2.0 * U0 * np.sinh(y_c / L) / (np.cosh(y_c / L) ** 3) * G
                V[t, j, i] = U0 * L * (1.0 / np.cosh(y_c / L)) ** 2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data,
        dimensions,
        mesh="flat",
        allow_time_extrapolation=allow_time_extrapolation,
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel to update the custom variable 'radius' in the particle by
    sampling from the radial distance field 'R'.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom particle class that includes:
      - radius: current radial distance from the center (dynamic).
      - radius_start: initial radial distance (static, set by sampling field).
    """
    fieldsetRR = radialrotation_fieldset()  # for the default initial condition
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Simple zonal periodic boundary condition kernel:
    If a particle leaves the domain on the west/east side,
    shift it to the opposite side.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    """
    Main driver script for demonstrating the flow fields and kernels.
    """
    ############################################################
    # 1) Radial rotation: single particle with an analytical kernel
    ############################################################
    fieldsetRR = radialrotation_fieldset()

    # Create a single particle at (lon=0, lat=4000) for 24h advection
    pset_rot = parcels.ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=0, lat=4000.0, time=0
    )

    # Execute with AdvectionAnalytical for 24 hours in one step (dt=inf)
    pset_rot.execute(
        pset_rot.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),  # total run time
        dt=np.inf,                    # single-step for the analytical solver
    )

    print("Radial Rotation Example:")
    print(f"  Particle radius at start of run: {pset_rot.radius_start[0]}")
    print(f"  Particle radius at end of run:   {pset_rot.radius[0]}")
    print(f"  Change in Particle radius:       {pset_rot.radius[0] - pset_rot.radius_start[0]}")
    print("")

    ############################################################
    # 2) Double Gyre example
    ############################################################
    # Create a time array from t=0 to t=3 in steps of 0.1 (arbitrary units).
    times_DG = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=times_DG)

    # Initialize particles on a grid in [0.15..1.85] x [0.15..0.85]
    X_DG, Y_DG = np.meshgrid(
        np.arange(0.15, 1.85, 0.1),
        np.arange(0.15, 0.85, 0.1),
        indexing="xy",
    )
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X_DG, lat=Y_DG)

    # Advect with AdvectionAnalytical (in a single step per final time).
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3.0,  # same units as times in field
    )

    # Compare with AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X_DG, lat=Y_DG)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,       # small time step
        runtime=3.0,   # same final time
    )

    # Visualize final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4 (Double Gyre)")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical (Double Gyre)")
    plt.legend()
    plt.title("Double Gyre: End positions for RK4 vs Analytical")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.show()

    ############################################################
    # 3) Bickley Jet example with periodic domain in zonal direction
    ############################################################
    times_BJ = np.arange(0, 1.1, 0.1) * 86400  # daily times (0..86400)
    fieldsetBJ = bickleyjet_fieldset(times=times_BJ)

    # Add constants for the domain to do a periodic halo
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particles across domain in a narrow band near y=0
    X_BJ, Y_BJ = np.meshgrid(
        np.arange(0, 19900, 100),
        np.arange(-100, 101, 100),
        indexing="xy",
    )

    # Advection with Analytical kernel
    psetBJ_aa = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_BJ, lat=Y_BJ, time=0
    )
    psetBJ_aa.execute(
        parcels.AdvectionAnalytical + psetBJ_aa.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Advection with RK4, same boundary conditions
    psetBJ_rk4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X_BJ, lat=Y_BJ)
    psetBJ_rk4.execute(
        parcels.AdvectionRK4 + psetBJ_rk4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetBJ_rk4.lon, psetBJ_rk4.lat, "r.", label="RK4 (Bickley Jet)")
    plt.plot(psetBJ_aa.lon, psetBJ_aa.lat, "b.", label="Analytical (Bickley Jet)")
    plt.legend()
    plt.title("Bickley Jet: End positions for RK4 vs Analytical")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.show()


if __name__ == "__main__":
    main()