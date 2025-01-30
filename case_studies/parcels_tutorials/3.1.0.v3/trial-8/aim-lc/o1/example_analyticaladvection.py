import parcels
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a fieldset for a radial rotation flow on a C-grid, with velocity
    fields U and V, and a radius field R.
    """
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Pre-allocate velocity and radius fields
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(x, y):
        # Return radius r and angle phi based on standard sqrt(x^2 + y^2) and arctan2
        return (np.sqrt(x**2 + y**2), np.arctan2(x, y))

    # One full rotation per day
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Fill velocity and radius fields
    for i in range(lon.size):
        for j in range(lat.size):
            r_main, phi_main = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_main  # radius if needed in a kernel

            # For C-grid: shift half a cell in x or y for correct velocity location
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2.0, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2.0)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # For C-grid velocities, specify the cgrid interpolation method
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double Gyre FieldSet following:
    Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002.
    Uses a c-grid velocity discretisation.
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    # Populate velocity fields
    for i in range(lon.size):
        for j in range(lat.size):
            # Shift half a cell for c-grid velocities
            x_shift = lon[i] - dx / 2.0
            y_shift = lat[j] - dy / 2.0

            for t in range(len(times)):
                time = times[t]
                f = (
                    delta * np.sin(omega * time) * (x_shift ** 2)
                    + (1 - 2 * delta * np.sin(omega * time)) * x_shift
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_shift)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * y_shift)
                    * (
                        2 * delta * np.sin(omega * time) * x_shift
                        + 1
                        - 2 * delta * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    # if only one time is provided, switch on time extrapolation
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field as implemented in:
    Hadjighasem et al. (2017), 10.1063/1.4982720
    Uses a c-grid velocity discretisation.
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

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)  # not used but kept for structure

    # Populate velocity fields
    for i in range(lon.size):
        for j in range(lat.size):
            x_shift = lon[i] - dx / 2.0
            y_shift = lat[j] - dy / 2.0

            for t in range(len(times)):
                time = times[t]

                # Complex exponent terms
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x_shift)
                F2 = f2 * np.exp(1j * k2 * x_shift)
                F3 = f3 * np.exp(1j * k3 * x_shift)

                # Real parts
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                U[t, j, i] = (
                    U0 / (np.cosh(y_shift / L) ** 2)
                    + 2 * U0 * np.sinh(y_shift / L) / (np.cosh(y_shift / L) ** 3) * G
                )
                V[t, j, i] = (
                    U0
                    * L
                    * (1.0 / np.cosh(y_shift / L)) ** 2
                    * G_x
                )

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
    Sample the radius R field at the particle location, to store in variable 'radius'.
    """
    # This uses normal Field sampling in Parcels
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example of a custom Particle class. Adds two radius variables, one that is
    updated by a kernel (radius), and one that is initialised from a field (radius_start).
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Enforces a periodic boundary condition in the zonal (east-west) direction.
    In the newer Parcels style, we add to particle_dlon rather than directly
    assigning to particle.lon. The final location is updated after the Kernel
    loop by Parcels.
    """
    if particle.lon < fieldset.halo_west:
        particle_dlon += fieldset.halo_east - fieldset.halo_west  # noqa
    elif particle.lon > fieldset.halo_east:
        particle_dlon -= fieldset.halo_east - fieldset.halo_west  # noqa


def main(args=None):
    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    # Start a single particle
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)

    # Execute: UpdateR + AdvectionAnalytical
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    # Print radius changes
    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Place a grid of particles using AdvectionAnalytical
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)

    psetAA.execute(
        parcels.AdvectionAnalytical,  # c-grid analytical kernel
        dt=np.inf,
        runtime=3,
    )

    # Place an identical grid of JIT particles, advected by RK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add halo for periodic boundary conditions in zonal direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # c-grid analytical approach with ZonalBC
    XBJ, YBJ = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=XBJ, lat=YBJ, time=0
    )

    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # JIT approach with RK4
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=XBJ, lat=YBJ)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()