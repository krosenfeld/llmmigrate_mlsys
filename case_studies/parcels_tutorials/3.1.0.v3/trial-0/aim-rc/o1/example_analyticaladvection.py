#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a 2D fieldset that generates a radial rotation flow field on a C-grid.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(lonval, latval):
        """Return the radius r and angle phi in radians from (0,0)."""
        return (
            np.sqrt(lonval**2 + latval**2),
            np.arctan2(lonval, latval),
        )

    # One full rotation per day:
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Fill in U, V, and R on a C-grid
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # V on corners in x-direction
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # U on corners in y-direction
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a 2D double-gyre fieldset as in:
    Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    # Shape is (time, lat, lon)
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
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

    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Create a 2D Bickley Jet fieldset as in:
    Hadjighasem et al 2017, 10.1063/1.4982720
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

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    # Shape is (time, lat, lon)
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t in range(len(times)):
                time = times[t]

                # Complex exponentials for the perturbations
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)

                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)

                G = np.real(F1 + F2 + F3)
                Gx = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2.0 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t, j, i] = U0 * L * (1.0 / (np.cosh(x2 / L) ** 2)) * Gx

                # P field (not used in the kernel but stored for demonstration)
                P[t, j, i] = 0.0  # Placeholder, can store e.g. pressure

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel that updates a particle's 'radius' variable using the R field.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom Particle class that includes a variable for radius.
    It also sets 'radius_start' (the initial radius) from the radialrotation_fieldset.
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel implementing zonal periodic boundary conditions.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function to demonstrate usage of the three fieldsets and kernels,
    comparing AdvectionAnalytical vs. AdvectionRK4 trajectories.
    """
    # 1) Radial Rotation Fieldset
    fieldsetRR = radialrotation_fieldset()

    # Single particle to demonstrate radial rotation
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)

    # Advection for 24 hours with Analytical kernel
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre Fieldset
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create a grid of particles
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # Advection with Analytical kernel
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # Advection with RK4 kernel
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Compare Analytical vs. RK4 end positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: End positions after 3 time units")
    plt.show()

    # 3) Bickley Jet Fieldset
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add zonal periodic boundaries
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Meshgrid for Bickley Jet
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # Advection with Analytical kernel + Zonal periodic BC
    psetAA = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Advection with RK4 kernel + Zonal periodic BC
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: End positions after 1 day")
    plt.show()


if __name__ == "__main__":
    main()