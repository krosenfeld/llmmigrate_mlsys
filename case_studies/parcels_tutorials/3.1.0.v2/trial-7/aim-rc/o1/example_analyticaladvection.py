import parcels
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a fieldset on a C-grid representing a 2D radial rotation.

    Parameters
    ----------
    xdim : int
        Size in x-direction (number of grid cells).
    ydim : int
        Size in y-direction (number of grid cells).

    Returns
    -------
    parcels.FieldSet
        A FieldSet with fields U, V, and R (radius).
    """
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays U (zonal velocity), V (meridional velocity), and R (radius)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # One full rotation in 24h
    omega = 2 * np.pi / delta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            r_val, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_val

            # V is determined by shifting lon half a grid cell west
            r_val_shifted, phi_shifted = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_val_shifted * np.sin(phi_shifted)

            # U is determined by shifting lat half a grid cell south
            r_val_shifted, phi_shifted = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_val_shifted * np.cos(phi_shifted)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Set the interpolation method for c-grid velocities
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double Gyre fieldset (c-grid), following Froyland and Padberg (2009):
    10.1016/j.physd.2009.03.002

    Parameters
    ----------
    times : np.ndarray
        Array of time values at which fields are defined.
    xdim : int
        Size in x-direction (number of grid cells).
    ydim : int
        Size in y-direction (number of grid cells).

    Returns
    -------
    parcels.FieldSet
        FieldSet with U and V fields for the double gyre.
    """
    A = 0.25
    deltaDG = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = (
                    deltaDG * np.sin(omega * time) * x1**2
                    + (1 - 2 * deltaDG * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2 * deltaDG * np.sin(omega * time) * x1
                        + 1
                        - 2 * deltaDG * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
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


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet fieldset (c-grid), as implemented in Hadjighasem et al. (2017):
    10.1063/1.4982720

    Parameters
    ----------
    times : np.ndarray
        Array of time values in seconds at which fields are defined.
    xdim : int
        Size in x-direction (number of grid cells).
    ydim : int
        Size in y-direction (number of grid cells).

    Returns
    -------
    parcels.FieldSet
        FieldSet with U, V, and P fields for the Bickley Jet.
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

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # Complex exponent for traveling waves
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)

                # Summation for real part
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data,
        dimensions,
        mesh="flat",
        allow_time_extrapolation=allow_time_extrapolation,
    )
    # Set c-grid velocity interpolation
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel function to update a particle's radius based on the underlying R field.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom particle class that stores the current radius and its initial value.
    """
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)


def ZonalBC(particle, fieldset, time):
    """
    Simple periodic boundary condition in the zonal (x) direction.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def init_radius_start(pset):
    """
    A small helper function to initialize each particle's radius_start
    from the R field at the start of the simulation.
    """
    for p in pset:
        p.radius_start = pset.fieldset.R[
            0, p.depth, p.lat, p.lon
        ]  # time=0 for initial condition


def main(args=None):
    # 1) Radial Rotation FieldSet
    fieldsetRR = radialrotation_fieldset()
    # Create a ParticleSet for the radial rotation
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)
    init_radius_start(pset)  # Initialize radius_start from the field

    # Execute with an "Analytical" advection kernel plus our UpdateR kernel
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start: {pset.radius_start[0]}")
    print(f"Particle radius at end  : {pset.radius[0]}")
    print(f"Change in Particle radius: {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre FieldSet
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create sets of particles
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)

    # (a) AdvectionAnalytical
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # (b) Standard RK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: RK4 vs. Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet FieldSet
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Periodic boundaries in the zonal direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particle sets: Analytical vs. RK4 with Zonal BC
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0
    )
    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    # Plot final positions of the two sets of particles to compare
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: RK4 vs. Analytical (with periodic BC)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
