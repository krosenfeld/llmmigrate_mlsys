import parcels
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a fieldset for a radial rotation flow.

    In Parcels <3.x, a 2D array (lat, lon) was typically sufficient. In 3.x,
    we add a dummy time and depth dimension (each size 1). This allows 
    indexing to remain consistent with kernels using 
    fieldset.R[time, particle.depth, particle.lat, particle.lon].
    """

    # Coordinates of the test fieldset (on C-grid)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays for U, V, R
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
            # For c-grid staggering in V:
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V_2d[j, i] = -omega * r * np.sin(phi)
            # For c-grid staggering in U:
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U_2d[j, i] = omega * r * np.cos(phi)

    # Reshape to [time, depth, lat, lon] so Parcels 3.x can index fields properly.
    U_4d = U_2d[np.newaxis, np.newaxis, ...]  # shape (1,1, ydim, xdim)
    V_4d = V_2d[np.newaxis, np.newaxis, ...]
    R_4d = R_2d[np.newaxis, np.newaxis, ...]

    time = np.array([0], dtype=np.float32)  # dummy single time
    depth = np.array([0], dtype=np.float32)  # dummy single depth

    data = {"U": U_4d, "V": V_4d, "R": R_4d}
    dimensions = {
        "time": time,
        "depth": depth,
        "lat": lat,
        "lon": lon,
    }

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=True
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double gyre fieldset with time dependence.

    For Parcels 3.x, we expand arrays to 4D shape [time, depth, lat, lon].
    """

    A = 0.25
    delta_gyre = 0.25  # rename to avoid shadowing timedelta
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U_3d = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V_3d = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = (
                    delta_gyre * np.sin(omega * time) * x1**2
                    + (1 - 2 * delta_gyre * np.sin(omega * time)) * x1
                )
                U_3d[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V_3d[t, j, i] = (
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

    # Expand to [time, depth, lat, lon]
    U_4d = U_3d[:, np.newaxis, :, :]
    V_4d = V_3d[:, np.newaxis, :, :]

    # For a single time, we allow extrapolation in time
    allow_time_extrapolation = True if len(times) == 1 else False

    depth = np.array([0], dtype=np.float32)
    data = {"U": U_4d, "V": V_4d}
    dimensions = {
        "time": times,
        "depth": depth,
        "lat": lat,
        "lon": lon,
    }

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet fieldset implementation.

    For Parcels 3.x, also expand to 4D [time, depth, lat, lon].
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

    U_3d = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V_3d = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    # P is in your original code but not used in kernels; keep for completeness
    P_3d = np.zeros((times.size, ydim, xdim), dtype=np.float32)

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
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                U_3d[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V_3d[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    # Expand to [time, depth, lat, lon]
    U_4d = U_3d[:, np.newaxis, :, :]
    V_4d = V_3d[:, np.newaxis, :, :]
    P_4d = P_3d[:, np.newaxis, :, :]

    # For a single time, allow extrapolation to avoid time-index issues
    allow_time_extrapolation = True if len(times) == 1 else False

    depth = np.array([0], dtype=np.float32)
    data = {"U": U_4d, "V": V_4d, "P": P_4d}
    dimensions = {
        "time": times,
        "depth": depth,
        "lat": lat,
        "lon": lon,
    }

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel that updates the particle radius from the R field.
    Note that in Parcels 3.x, indexing a 2D field that is given as [time, depth, lat, lon]
    requires the same indexing order in the kernel. 
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom Particle class with extra Variables 'radius' and 'radius_start'.
    """

    # We define the radial-rotation fieldset once, to read out R so we can
    # set radius_start to that field's value. 
    # In Parcels 3.x, you can still initialize a Variable with a Field object.
    fieldsetRR = radialrotation_fieldset()

    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Periodic boundary condition in the zonal direction.

    This is used in combination with add_periodic_halo(...) so that
    we keep wrapping in the kernel as well.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    pset = parcels.ParticleSet(
        fieldset=fieldsetRR,
        pclass=MyParticle,
        lon=0,
        lat=4e3,
        time=0
    )

    # Combine our custom kernel UpdateR with the built-in analytical integrator
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run   {pset.radius[0]}")
    print(f"Change in Particle radius      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create an initial mesh of particles
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(
        fieldset=fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y
    )

    # Advection with the built-in Analytical integrator
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Compare with AdvectionRK4
    psetRK4 = parcels.ParticleSet(
        fieldset=fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y
    )
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,
        runtime=3,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: RK4 vs Analytical")
    plt.show()

    # 3) Bickley Jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Mesh of particles
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # Advection with analytical integrator plus ZonalBC kernel
    psetAA = parcels.ParticleSet(
        fieldset=fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0
    )
    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # Compare with AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: RK4 vs Analytical + Periodic BC")
    plt.show()


if __name__ == "__main__":
    main()
