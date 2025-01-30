import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
from parcels import FieldSet, ParticleSet, JITParticle, ScipyParticle, Variable

# If your version of Parcels does not have AdvectionAnalytical,
# comment out this import or replace it with your own custom kernel.
try:
    from parcels import AdvectionAnalytical
except ImportError:
    # Provide a dummy placeholder if AdvectionAnalytical is not available
    AdvectionAnalytical = None

from parcels import AdvectionRK4


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a 2D rotating field (radial rotation), on a C-grid in meters.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Prepare arrays
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(llon, llat):
        """
        Polar coordinates: return radius r and angle phi (with a particular definition).
        """
        return np.sqrt(llon**2 + llat**2), np.arctan2(llon, llat)

    # One rotation per day:
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Populate the velocity and radius fields
    for i in range(lon.size):
        for j in range(lat.size):
            rxy, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = rxy
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])      # for c-grid V
            V[j, i] = -omega * r * np.sin(phi)
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)      # for c-grid U
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat")
    # Indicate that U and V are on a C-grid
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Classic Double Gyre flow field, following Froyland and Padberg (2009).
    times: 1D np.array of timesteps (float) at which velocities are given
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            xx = lon[i] - dx / 2
            yy = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = delta * np.sin(omega * time) * xx**2 + (1 - 2 * delta * np.sin(omega * time)) * xx
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * yy)
                V[t, j, i] = (
                    np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * yy)
                    * (2 * delta * np.sin(omega * time) * xx + 1 - 2 * delta * np.sin(omega * time))
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # If only one time is provided, allow time extrapolation
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field, as in Hadjighasem et al. (2017).
    times: 1D np.array of timesteps (in seconds) at which velocities are given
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
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # not used but included

    for i in range(xdim):
        for j in range(ydim):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # Complex exponent-based wave modes
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)

                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)  # d/dx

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
    """
    Kernel to update a 'radius' variable based on the R field in the FieldSet.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(ScipyParticle):
    """
    Example custom Particle class that has two extra variables: 'radius' and 'radius_start'.
    """
    radius = Variable("radius", dtype=np.float32, initial=0.0)
    # We'll initialize radius_start after ParticleSet creation, so it accurately reflects the initial location
    radius_start = Variable("radius_start", dtype=np.float32, initial=0.0)


def ZonalBC(particle, fieldset, time):
    """
    Kernel for zonal periodic boundary conditions, using fieldset constants
    'halo_west' and 'halo_east'.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function that demonstrates using the radial-rotation field,
    double gyre, and Bickley Jet field sets with both an Analytical
    integrator (if available) and the classical RK4 integrator.
    """
    # 1) RADIAL ROTATION EXAMPLE
    fieldsetRR = radialrotation_fieldset()

    # Create ParticleSet of custom Particles
    pset = ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)
    # Set the initial radius_start based on the R Field
    for p in pset:
        p.radius_start = fieldsetRR.R[0, p.depth, p.lat, p.lon]

    # Run with kernel that updates radius plus either AdvectionAnalytical or a fallback
    if AdvectionAnalytical is not None:
        kernel = pset.Kernel(UpdateR) + AdvectionAnalytical
    else:
        # Fallback to e.g. AdvectionRK4 if AdvectionAnalytical is not available
        kernel = pset.Kernel(UpdateR) + AdvectionRK4

    pset.execute(
        kernel,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset[0].radius_start}")
    print(f"Particle radius at end of run {pset[0].radius}")
    print(f"Change in Particle radius {pset[0].radius - pset[0].radius_start}\n")

    # 2) DOUBLE GYRE EXAMPLE
    times = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=times)

    # Create ParticleSets
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = ParticleSet(fieldsetDG, pclass=ScipyParticle, lon=X, lat=Y)
    if AdvectionAnalytical is not None:
        psetAA.execute(AdvectionAnalytical, dt=np.inf, runtime=3)
    else:
        psetAA.execute(AdvectionRK4, dt=0.01, runtime=3)

    psetRK4 = ParticleSet(fieldsetDG, pclass=JITParticle, lon=X, lat=Y)
    psetRK4.execute(AdvectionRK4, dt=0.01, runtime=3)

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical" if AdvectionAnalytical else "RK4 (fallback)")
    plt.title("Double Gyre: Final Particle Positions")
    plt.legend()
    plt.show()

    # 3) BICKLEY JET EXAMPLE
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal periodic halo
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA = ParticleSet(fieldsetBJ, pclass=ScipyParticle, lon=X, lat=Y, time=0)
    if AdvectionAnalytical is not None:
        kernelBJ_analytical = AdvectionAnalytical + psetAA.Kernel(ZonalBC)
    else:
        kernelBJ_analytical = AdvectionRK4 + psetAA.Kernel(ZonalBC)

    psetAA.execute(kernelBJ_analytical, dt=np.inf, runtime=timedelta(days=1))

    psetRK4 = ParticleSet(fieldsetBJ, pclass=JITParticle, lon=X, lat=Y)
    kernelBJ_RK4 = AdvectionRK4 + psetRK4.Kernel(ZonalBC)
    psetRK4.execute(kernelBJ_RK4, dt=timedelta(minutes=5), runtime=timedelta(days=1))

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical" if AdvectionAnalytical else "RK4 (fallback)")
    plt.title("Bickley Jet: Final Particle Positions")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()