#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta

import parcels
from parcels import (
    FieldSet,
    ParticleSet,
    ScipyParticle,
    JITParticle,
    AdvectionRK4,
    AdvectionEE_Cgrid,  # Euler-forward scheme on C-grid
)

# ------------------------------------------------------------------------------
# Temporary mapping so that "AdvectionAnalytical" calls the C-grid Euler-forward solver
# If you have a custom "AdvectionAnalytical" kernel you want to keep, define that here.
AdvectionAnalytical = AdvectionEE_Cgrid

# ------------------------------------------------------------------------------
def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a fieldset with a radial rotation field on a C-grid.
    Updated to include a dummy time dimension so indexing via [time, ...] works in Parcels 3.x.
    """
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays R (radius), U (zonal velocity) and V (meridional velocity)
    U_2d = np.zeros((lat.size, lon.size), dtype=np.float32)
    V_2d = np.zeros((lat.size, lon.size), dtype=np.float32)
    R_2d = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    omega = 2 * np.pi / delta(days=1).total_seconds()
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R_2d[j, i] = r
            # V is set at the half-shift in lon
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V_2d[j, i] = -omega * r * np.sin(phi)
            # U is set at the half-shift in lat
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U_2d[j, i] = omega * r * np.cos(phi)

    # Add a dummy time dimension of length 1 so we can safely index with 'time'
    time_arr = np.array([0], dtype=np.float64)
    U = U_2d[np.newaxis, ...]
    V = V_2d[np.newaxis, ...]
    R = R_2d[np.newaxis, ...]

    data = {"U": U, "V": V, "R": R}
    dimensions = {"time": time_arr, "lat": lat, "lon": lon}
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=True
    )

    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Implemented following Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002"""
    A = 0.25
    delta_ = 0.25  # rename 'delta' to 'delta_' to avoid shadowing the timedelta import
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
                    delta_ * np.sin(omega * time) * x1**2
                    + (1 - 2 * delta_ * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2 * delta_ * np.sin(omega * time) * x1
                        + 1
                        - 2 * delta_ * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """Bickley Jet Field as implemented in Hadjighasem et al 2017, 10.1063/1.4982720"""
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
                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    # Because we introduced a dummy time dimension in radialrotation_fieldset,
    # we can simply do:
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(ScipyParticle):
    """
    Custom particle class that includes a radius and radius_start variable.
    """
    # Pre-create a static fieldset for initializing radius_start, if desired
    fieldsetRR = radialrotation_fieldset()

    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Radial rotation fieldset and single-particle experiment
    fieldsetRR = radialrotation_fieldset()
    pset = ParticleSet(
        fieldset=fieldsetRR, pclass=MyParticle,
        lon=[0], lat=[4000], time=[0]
    )

    pset.execute(
        pset.Kernel(UpdateR) + AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    # Access custom variables
    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre fieldset and multi-particle experiment
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # Advection with "Analytical" (mapped to Euler forward on a C-grid)
    psetAA = ParticleSet(
        fieldset=fieldsetDG,
        pclass=ScipyParticle,
        lon=X, lat=Y
    )
    psetAA.execute(
        AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Advection with RK4
    psetRK4 = ParticleSet(
        fieldset=fieldsetDG,
        pclass=JITParticle,
        lon=X, lat=Y
    )
    psetRK4.execute(
        AdvectionRK4,
        dt=0.01,
        runtime=3
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet fieldset & periodic boundary conditions
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    psetAA = ParticleSet(
        fieldset=fieldsetBJ,
        pclass=ScipyParticle,
        lon=X, lat=Y, time=0
    )

    psetAA.execute(
        AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # Compare with RK4
    psetRK4 = ParticleSet(
        fieldset=fieldsetBJ,
        pclass=JITParticle,
        lon=X, lat=Y
    )
    psetRK4.execute(
        AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
