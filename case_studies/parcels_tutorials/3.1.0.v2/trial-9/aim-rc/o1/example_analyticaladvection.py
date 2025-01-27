
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta

import parcels
from parcels import FieldSet, ParticleSet, Variable, JITParticle, ScipyParticle


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    A radial rotation fieldset on a C-grid, centered on (0, 0).
    Returns U, V velocities that rotate around the origin, plus a radius field R.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    omega = 2 * np.pi / delta(days=1).total_seconds()

    def calc_r_phi(ln, lt):
        """Compute radius and angle for position (ln, lt)."""
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    for i in range(lon.size):
        for j in range(lat.size):
            # Radius at cell center
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # Approx velocities on a C-grid
            rV, phiV = calc_r_phi(lon[i] - dx / 2.0, lat[j])
            rU, phiU = calc_r_phi(lon[i], lat[j] - dy / 2.0)

            V[j, i] = -omega * rV * np.sin(phiV)
            U[j, i] = omega * rU * np.cos(phiU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}

    fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double Gyre fieldset, discretized on a C-grid.
    Implemented following Froyland and Padberg (2009).
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t_index, t_val in enumerate(times):
                f = delta * np.sin(omega * t_val) * x1**2 + \
                    (1 - 2 * delta * np.sin(omega * t_val)) * x1
                U[t_index, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t_index, j, i] = np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * x2) * (
                    2 * delta * np.sin(omega * t_val) * x1
                    + 1
                    - 2 * delta * np.sin(omega * t_val)
                )

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}

    # If times has length 1, we allow time extrapolation
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet fieldset, based on:
    Hadjighasem et al. (2017). 
    This domain is "x" in [0, π*r0], "y" in [-b/2, b/2].
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    b = 7000.0

    # Wavenumbers for modes
    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0

    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3

    c3 = 0.461 * U0
    c2 = 0.205 * U0
    # c1 is chosen so that c2-c3 scales with the ratio of wavenumbers
    c1 = c3 + ((np.sqrt(5.0) - 1.0) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size
    a = np.pi * r0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t_index, t_val in enumerate(times):
                # Complex exponent factors
                f1 = eps1 * np.exp(-1j * k1 * c1 * t_val)
                f2 = eps2 * np.exp(-1j * k2 * c2 * t_val)
                f3 = eps3 * np.exp(-1j * k3 * c3 * t_val)

                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)

                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                denom = np.cosh(x2 / L)
                U[t_index, j, i] = (U0 / denom**2) + 2 * U0 * (np.sinh(x2 / L) / denom**3) * G
                V[t_index, j, i] = U0 * L * (1.0 / denom**2) * G_x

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
    """Kernel that updates the particle.radius based on the R field."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def set_radius_start(particle, fieldset, time):
    """
    Kernel that sets the initial radius_start for a particle from
    the fieldset's R field.
    """
    particle.radius_start = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(ScipyParticle):
    """
    Particle class that stores an evolving radius, and also stores an initial
    radius value. The radius_start is assigned using a dedicated kernel
    so that it is read once from the field on initialization.
    """
    radius = Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = Variable("radius_start", dtype=np.float32, initial=0.0)


def ZonalBC(particle, fieldset, time):
    """Kernel for zonal periodic boundary conditions."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Radial Rotation example
    fieldsetRR = radialrotation_fieldset()
    pset = ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000.0], time=0
    )

    # First, set the radius_start from field R, then Advect
    init_kernel = pset.Kernel(set_radius_start)
    pset.execute(init_kernel, runtime=0, dt=0)  # Single call to set initial radius_start

    # Now run for 24 h with an "analytical advection" approach
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run: {pset[0].radius_start}")
    print(f"Particle radius at end of run:   {pset[0].radius}")
    print(f"Change in Particle radius:       {pset[0].radius - pset[0].radius_start}")

    # 2) Double Gyre test
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))
    # Place particles on grid
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = ParticleSet(fieldsetDG, pclass=ScipyParticle, lon=X, lat=Y)

    # Compute trajectories using AdvectionAnalytical
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # Now compare with AdvectionRK4 using JIT
    psetRK4 = ParticleSet(fieldsetDG, pclass=JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre end positions")
    plt.show()

    # 3) Bickley Jet test
    timesBJ = np.arange(0, 1.1, 0.1) * 86400.0
    fieldsetBJ = bickleyjet_fieldset(times=timesBJ)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particle set
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAnalytical = ParticleSet(fieldsetBJ, pclass=ScipyParticle, lon=X, lat=Y, time=0)
    # AdvectionAnalytical with ZonalBC
    psetAnalytical.execute(
        parcels.AdvectionAnalytical + psetAnalytical.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # Compare with RK4 + ZonalBC
    psetRK4_BJ = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y)
    psetRK4_BJ.execute(
        parcels.AdvectionRK4 + psetRK4_BJ.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    # Plot final positions
    plt.figure()
    plt.plot(psetRK4_BJ.lon, psetRK4_BJ.lat, "r.", label="RK4")
    plt.plot(psetAnalytical.lon, psetAnalytical.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet end positions")
    plt.show()


if __name__ == "__main__":
    main()