"""Refactored code, maintaining style, functionality, and structure for Parcels compatibility."""

import parcels
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

def radialrotation_fieldset(xdim=201, ydim=201):
    """Create a 2D flat C-grid FieldSet that rotates radially over one day."""
    # Domain dimensions (square of side 20 km)
    a = b = 20000.0
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    # Prepare velocity and radius arrays
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        """Compute polar coords (r, phi) from Cartesian (ln, lt)."""
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # Rotation period is 1 day
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Fill velocity arrays for a C-grid. In C-grid, U is offset in lat and V in lon.
    for i in range(lon.size):
        for j in range(lat.size):
            # The radius is computed at central points
            r_central, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_central

            # For V, shift in longitude by half a cell
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -(omega * r_v * np.sin(phi_v))

            # For U, shift in latitude by half a cell
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Double Gyre flow field on a C-grid, following Froyland and Padberg, 2009."""
    A = 0.25
    delta_ = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0  # Domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            # Center the C-grid offsets
            x1 = lon[i] - dx / 2
            y1 = lat[j] - dy / 2
            for t_i, t_val in enumerate(times):
                f = (delta_ * np.sin(omega * t_val) * x1**2 +
                     (1.0 - 2 * delta_ * np.sin(omega * t_val)) * x1)
                U[t_i, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y1)
                V[t_i, j, i] = (np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y1) *
                                (2 * delta_ * np.sin(omega * t_val) * x1 +
                                 1.0 - 2 * delta_ * np.sin(omega * t_val)))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # If we have only one time, allow extension (extrapolation) of time
    allow_time_extrapolation = (times.size == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """Bickley Jet flow field on a C-grid. Based on Hadjighasem et al., 2017."""
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    # Wavenumbers / wave speeds
    k1 = 2.0 * 1.0 / r0
    k2 = 2.0 * 2.0 / r0
    k3 = 2.0 * 3.0 / r0
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5.0) - 1.0) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size: x in [0, pi*r0], y in [-3500, 3500]
    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # Not used, but can be extended

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2
            y1 = lat[j] - dy / 2
            for t_i, t_val in enumerate(times):
                # Exponential waves
                f1 = eps1 * np.exp(-1j * k1 * c1 * t_val)
                f2 = eps2 * np.exp(-1j * k2 * c2 * t_val)
                f3 = eps3 * np.exp(-1j * k3 * c3 * t_val)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                # Evaluate velocity
                sech_y = 1.0 / (np.cosh(y1 / L))
                U[t_i, j, i] = U0 * sech_y**2 + 2.0 * U0 * np.sinh(y1 / L) * sech_y**3 * G
                V[t_i, j, i] = U0 * L * (sech_y**2) * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = (times.size == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """Sample the radius field R and store in the Particle's radius variable."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """Example custom particle class for radial rotation."""
    # Preload a fieldset reference to initialize radius_start
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """Zonal periodic boundary condition."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Radial rotation example with an Analytical kernel
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0.0, lat=4000.0, time=0.0)

    # Execute with an analytical kernel. dt set to infinity (one-step).
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )
    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre example
    timesDG = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=timesDG)

    # Start a grid of particles in [0.15..1.85] X [0.15..0.85]
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3.0,
    )

    # Compare with a numerical integrator (AdvectionRK4):
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,
        runtime=3.0,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "ro", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "bo", label="Analytical")
    plt.title("Double Gyre: RK4 vs. Analytical Kernel")
    plt.legend()
    plt.show()

    # 3) Bickley Jet example
    # domain in x ~ [0..pi*r0], times up to 1 day (0..1 in days * 86400 => 0..86400 seconds)
    timesBJ = np.arange(0, 1.1, 0.1) * 86400
    fieldsetBJ = bickleyjet_fieldset(times=timesBJ)

    # Add constants for the domain west/east boundaries
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particles initially spaced in x from 0..19800, y from -100..100
    Xb, Yb = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetB_AA = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xb, lat=Yb, time=0.0)
    # Analytical kernel with a custom boundary condition
    psetB_AA.execute(
        parcels.AdvectionAnalytical + psetB_AA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Compare with RK4
    psetB_RK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xb, lat=Yb)
    psetB_RK4.execute(
        parcels.AdvectionRK4 + psetB_RK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetB_RK4.lon, psetB_RK4.lat, "ro", label="RK4")
    plt.plot(psetB_AA.lon, psetB_AA.lat, "bo", label="Analytical")
    plt.title("Bickley Jet: RK4 vs. Analytical Kernel with Periodic BC")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()