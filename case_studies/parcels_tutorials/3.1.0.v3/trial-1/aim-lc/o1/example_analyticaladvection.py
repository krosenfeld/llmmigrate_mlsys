import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Creates a fieldset for a radial rotation flow. The domain is [-a/2, a/2] x [-b/2, b/2]
    on a C-grid (staggers velocity).
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # Angular velocity for a 1-day period
    omega = 2.0 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            # Center V on West face
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            # Center U on South face
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Implements a Double Gyre Fieldset following 
    Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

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
                # c-grid: U at south face, V at west face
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
    Bickley Jet Field as implemented in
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

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # complex exponent helpers
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))
                # c-grid
                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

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
    Updates the 'radius' variable of the particle based on the R field,
    at the Particle location.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    A custom Particle class that also stores a 'radius' and 'radius_start'.
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable(
        "radius_start", dtype=np.float32, initial=fieldsetRR.R
    )


def ZonalBC(particle, fieldset, time):
    """
    Zonal periodic boundary condition. If the particle crosses
    the west boundary, shift it to the east boundary (and vice versa).
    """
    # In modern Parcels versions, it's recommended to adjust
    # particle_dlon instead of particle.lon directly for truly
    # commutative kernels. However, since the code structure
    # here is minimal, we keep it simple as direct updates.
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) A radial-rotation flow example
    fieldsetRR = radialrotation_fieldset()

    # Place a single particle
    pset = parcels.ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0
    )

    # The original code used 'AdvectionAnalytical' with dt=np.inf.
    # We replace that with AdvectionRK4 and a large dt,
    # and run for 24 hours total.
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionRK4,
        runtime=timedelta(hours=24),
        dt=timedelta(hours=24),
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) A double-gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create a mesh of initial positions
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(
        fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y
    )

    # Again, replacing AdvectionAnalytical with AdvectionRK4
    # to keep the same concept of a single-step approach,
    # we choose dt=3 so we do exactly 1 step in 3 time units.
    psetAA.execute(
        parcels.AdvectionRK4,
        dt=3,       # Single-step (massive dt)
        runtime=3,  # 3 time units total
    )

    # Now compare with a standard multiple-step approach
    psetRK4 = parcels.ParticleSet(
        fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y
    )
    # here we do normal time stepping dt=0.01
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,
        runtime=3,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4 (multi-step)")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="RK4 (single-step)")
    plt.legend()
    plt.show()

    # 3) A Bickley Jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # A small cluster of particles
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0
    )

    # Replace AdvectionAnalytical with single-step AdvectionRK4
    psetAA.execute(
        parcels.AdvectionRK4 + psetAA.Kernel(ZonalBC),
        dt=timedelta(days=1),
        runtime=timedelta(days=1),
    )

    # Compare with a multi-step AdvectionRK4 approach
    psetRK4 = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y
    )
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4 (multi-step)")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="RK4 (one big step)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()