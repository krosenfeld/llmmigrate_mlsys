"""Refactored code compatible with modern Parcels versions, preserving structure and functionality."""

import numpy as np
import matplotlib.pyplot as plt
import parcels
from datetime import timedelta


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a rotating field on a C-grid, returning a Parcels FieldSet.
    The flow rotates around the origin with a fixed angular velocity.

    :param xdim: number of points in x-direction
    :param ydim: number of points in y-direction
    :return: parcels.FieldSet
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(x, y):
        return np.sqrt(x**2 + y**2), np.arctan2(x, y)

    # One full rotation per day
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            r_c, phi_c = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_c

            # For V, shift lon by half a grid cell
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # For U, shift lat by half a grid cell
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dims = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dims, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Construct a double-gyre flow FieldSet on a C-grid, as in:
    Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002

    :param times: array of time snapshots
    :param xdim: number of points in x-direction
    :param ydim: number of points in y-direction
    :return: parcels.FieldSet
    """
    A = 0.25
    delta_ = 0.25
    omega = 2 * np.pi
    a, b = 2, 1

    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]
    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_shift = lon[i] - dx / 2
            y_shift = lat[j] - dy / 2
            for t_index in range(len(times)):
                tval = times[t_index]
                f_xy = (delta_ * np.sin(omega * tval) * x_shift**2
                        + (1 - 2 * delta_ * np.sin(omega * tval)) * x_shift)
                U[t_index, j, i] = -np.pi * A * np.sin(np.pi * f_xy) * np.cos(np.pi * y_shift)
                V[t_index, j, i] = (np.pi * A * np.cos(np.pi * f_xy) * np.sin(np.pi * y_shift)
                                    * ((2 * delta_ * np.sin(omega * tval) * x_shift)
                                       + (1 - 2 * delta_ * np.sin(omega * tval))))

    data = {"U": U, "V": V}
    dims = {"lon": lon, "lat": lat, "time": times}
    allow_extrap = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=allow_extrap
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Construct a Bickley Jet flow FieldSet on a C-grid, as in:
    Hadjighasem et al. (2017), 10.1063/1.4982720

    :param times: array of time snapshots
    :param xdim: number of points in x-direction
    :param ydim: number of points in y-direction
    :return: parcels.FieldSet
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # for possible usage

    for i in range(xdim):
        for j in range(ydim):
            x_shift = lon[i] - dx / 2
            y_shift = lat[j] - dy / 2
            for t_index, tval in enumerate(times):
                f1 = eps1 * np.exp(-1j * k1 * c1 * tval) * np.exp(1j * k1 * x_shift)
                f2 = eps2 * np.exp(-1j * k2 * c2 * tval) * np.exp(1j * k2 * x_shift)
                f3 = eps3 * np.exp(-1j * k3 * c3 * tval) * np.exp(1j * k3 * x_shift)
                f_sum = f1 + f2 + f3
                real_G = np.real(f_sum)
                real_Gx = np.real(1j * k1 * f1 + 1j * k2 * f2 + 1j * k3 * f3)

                U[t_index, j, i] = (U0 / (np.cosh(y_shift / L) ** 2)
                                    + 2 * U0 * np.sinh(y_shift / L)
                                    / (np.cosh(y_shift / L) ** 3) * real_G)
                V[t_index, j, i] = U0 * L * (1.0 / np.cosh(y_shift / L) ** 2) * real_Gx

    data = {"U": U, "V": V, "P": P}
    dims = {"lon": lon, "lat": lat, "time": times}
    allow_extrap = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dims, mesh="flat", allow_time_extrapolation=allow_extrap
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """Kernel to update particle radius."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example particle subclass with an extra 'radius' variable.
    We also store a 'radius_start' for the initial radius (sampled from the field).
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32,
                                   initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel for zonal periodic boundary conditions.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # First example: radial rotation
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    # Single step (Analytical) rotation for 24 hours
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in radius:               {pset.radius[0] - pset.radius_start[0]}")

    # Second example: double gyre
    times_dg = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=times_dg)

    X_dg, Y_dg = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle,
                                 lon=X_dg, lat=Y_dg)

    # Analytical advection: single-step from t0 to t1
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Compare with RK4 stepping
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle,
                                  lon=X_dg, lat=Y_dg)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,
        runtime=3,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre trajectories")
    plt.legend()
    plt.show()

    # Third example: Bickley Jet
    times_bj = np.arange(0, 1.1, 0.1) * 86400  # up to ~1 day, in seconds
    fieldsetBJ = bickleyjet_fieldset(times=times_bj)

    # Add periodic halo in the zonal direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X_bj, Y_bj = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle,
                                    lon=X_bj, lat=Y_bj, time=0)

    # Single-step Bickley Jet
    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Compare with RK4 stepping
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle,
                                     lon=X_bj, lat=Y_bj)
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "ro", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "bo", label="Analytical")
    plt.title("Bickley Jet trajectories")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()