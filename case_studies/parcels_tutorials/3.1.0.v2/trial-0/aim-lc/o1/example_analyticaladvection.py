"""
Refactored code to maintain compatibility with the modern Parcels library.  
Style, functionality, and structure remain the same as the original code.
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a FieldSet for a rotating flow on a C-grid. The velocity is set so
    that flow circles around the origin in one day.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        """Calculate radial (r) and polar angle (phi) for coordinates ln, lt."""
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # One rotation per day:
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            # Radius from center:
            r_main, phi_main = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_main

            # Eastward velocity (U) on the C-grid requires sampling at half-grid in y:
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            # U = r * d(phi)/dt => r * omega * cos(phi)
            U[j, i] = omega * r_u * np.cos(phi_u)

            # Northward velocity (V) on the C-grid requires sampling at half-grid in x:
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            # V = r * d(phi)/dt => -r * omega * sin(phi)
            V[j, i] = -omega * r_v * np.sin(phi_v)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Construct a double-gyre flow field on a C-grid.
    Follows Froyland and Padberg (2009).
    """
    A = 0.25
    delta_gyre = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            # half-grid shift
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t_index, time in enumerate(times):
                f = delta_gyre * np.sin(omega * time) * x1**2 + (
                    1 - 2 * delta_gyre * np.sin(omega * time)
                ) * x1
                U[t_index, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t_index, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2 * delta_gyre * np.sin(omega * time) * x1
                        + 1
                        - 2 * delta_gyre * np.sin(omega * time)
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
    Construct a Bickley Jet field on a C-grid, following:
    Hadjighasem et al. (2017), 10.1063/1.4982720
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
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t_index, time in enumerate(times):
                # Complex exponent forms
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)

                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                U[t_index, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t_index, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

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
    """Kernel function to update particle radius from the field R."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example of a custom Particle class inheriting from ScipyParticle.
    We store 'radius' and an initial 'radius_start' for demonstration,
    using the radialrotation_fieldset() as default for initialization.
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel to implement zonal (x-direction) periodic boundary conditions.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) A rotating flow on a C-grid:
    fieldsetRR = radialrotation_fieldset()

    # Place one particle 4 km north of the origin:
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)

    # Use an analytical integrator for a single big step (dt=np.inf) over 24 hours:
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre setup:
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # First, run once with AdvectionAnalytical:
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # Then run with a standard integrator (RK4):
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Plot final positions for comparison:
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet setup:
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic BC:
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    Xb, Yb = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # Again, run once with AdvectionAnalytical + BC:
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xb, lat=Yb, time=0
    )
    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Then run with RK4 + BC:
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xb, lat=Yb)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions:
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()