
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta

# Import parcels objects and classes directly from parcels
from parcels import (
    FieldSet,
    ParticleSet,
    Field,
    Variable,
    JITParticle,
    ScipyParticle,
    AdvectionRK4,
    AdvectionEE,
    ErrorCode,
)

# If your code relies on the built-in "AdvectionAnalytical" kernel from older
# c-grid tutorials, import it from parcels.kernels.cgrid (which may have changed location):
try:
    from parcels.kernels.cgrid import AdvectionAnalytical
except ImportError:
    # If AdvectionAnalytical is not available in your Parcels version, you may
    # need to copy/paste its definition from an older tutorial or use an alternative
    # kernel (e.g. AdvectionEE, AdvectionRK4, etc.).
    AdvectionAnalytical = AdvectionRK4


def radialrotation_fieldset(xdim=201, ydim=201):
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000 
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays R (radius), U (zonal velocity) and V (meridional velocity)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    omega = 2 * np.pi / delta(days=1).total_seconds()
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
    # Assign c-grid velocity interpolation for U, V
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Double Gyre Field, following Froyland and Padberg (2009)."""
    A = 0.25
    delta_val = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # Domain size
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
                    delta_val * np.sin(omega * time) * x1**2
                    + (1 - 2 * delta_val * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (
                        2 * delta_val * np.sin(omega * time) * x1
                        + 1
                        - 2 * delta_val * np.sin(omega * time)
                    )
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """Bickley Jet Field as in Hadjighasem et al., 2017."""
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
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    # In Parcels v3.x, the indexing is [time, depth, lat, lon] for 2D fields with no depth/time dimension.
    # If R has only a single time and depth level, we can pass 0 for those dimensions:
    particle.radius = fieldset.R[0, 0, particle.lat, particle.lon]


def ZonalBC(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


# Define a custom Particle class with custom Variables
class MyParticle(ScipyParticle):
    radius = Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = Variable("radius_start", dtype=np.float32, initial=0.0)


def main(args=None):
    # Create the radial rotation fieldset
    fieldsetRR = radialrotation_fieldset()

    # Create a single particle in that field; time=0, lon=0, lat=4e3
    pset = ParticleSet(
        fieldset=fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=[0]
    )

    # At creation, store the initial radius in radius_start
    pset.execute(
        pset.Kernel(UpdateR),  # single step to set the radius from field
        runtime=0,
        dt=0
    )
    # Copy that newly assigned radius into radius_start
    for p in pset:
        p.radius_start = p.radius

    # Now do one big "Analytical" advection step over 24 hours
    pset.execute(
        pset.Kernel(UpdateR) + AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run   {pset.radius[0]}")
    print(f"Change in Particle radius      {pset.radius[0] - pset.radius_start[0]}")

    # Create a double-gyre fieldset and run a set of particles through it
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = ParticleSet(fieldsetDG, pclass=ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Now compare with an RK4 integration
    psetRK4 = ParticleSet(fieldsetDG, pclass=JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        AdvectionRK4, dt=0.01, runtime=3,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    # Bickley Jet fieldset
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)
    # Add constants for periodic BC
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = ParticleSet(fieldsetBJ, pclass=ScipyParticle, lon=X, lat=Y, time=0)

    psetAA.execute(
        AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    psetRK4 = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y)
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