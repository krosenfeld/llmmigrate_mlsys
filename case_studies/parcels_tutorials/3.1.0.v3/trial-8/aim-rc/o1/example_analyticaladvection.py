import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels
from parcels import AdvectionAnalytical, AdvectionRK4


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a FieldSet for rotational flow in a radial pattern.
    Uses a mesh='flat' coordinate system and c-grid velocity interpolation.
    """
    # Coordinates of the test fieldset (on C-grid in m)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays for radius and c-grid velocities
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    # Helper function for computing radius r and angle phi
    def calc_r_phi(x, y):
        return np.sqrt(x**2 + y**2), np.arctan2(x, y)

    # Angular velocity for one full rotation per day
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Populate arrays
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            r, phi = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            r, phi = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r * np.cos(phi)

    # Construct FieldSet from data
    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a FieldSet for the Double Gyre flow.
    Implemented following Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    # Domain size
    a, b = 2, 1
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Initialize velocity arrays
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    # Populate arrays
    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = delta * np.sin(omega * time) * x1**2 + (1 - 2 * delta * np.sin(omega * time)) * x1
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (2 * delta * np.sin(omega * time) * x1 + 1 - 2 * delta * np.sin(omega * time))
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
    Create a FieldSet for the Bickley Jet flow.
    Implemented according to Hadjighasem et al. (2017), 10.1063/1.4982720
    """
    # Physical parameters
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1, k2, k3 = 2 * 1 / r0, 2 * 2 / r0, 2 * 3 / r0
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size
    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Arrays for the fields
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)  # Optionally used

    # Populate arrays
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

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel to update Particle.radius from the R field in the radialrotation fieldset.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom Particle class for the radial rotation example,
    adding two extra Variables to store radius.
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel for periodic boundary conditions in the zonal (east-west) direction.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function running several example simulations:
      1) Radial rotation with an Analytical integrator.
      2) Double Gyre with both Analytical and RK4 integrators.
      3) Bickley Jet with periodic boundary conditions,
         comparing Analytical vs. RK4 integrators.
    """

    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    # Create a single MyParticle. This particle has radius variables.
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    # Run for 1 day using AdvectionAnalytical
    pset.execute(
        pset.Kernel(UpdateR) + AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    # Print changes in radius
    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Place a grid of particles in the domain
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # Execute Analytical advection
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Now compare to an RK4 simulation
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(AdvectionRK4, dt=0.01, runtime=3)

    # Plot results of the double gyre
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Define initial particle location grid
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # AdvectionAnalytical with ZonalBC
    psetAA = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0)
    psetAA.execute(
        AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Compare to AdvectionRK4 with the same BC
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Plot results
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()