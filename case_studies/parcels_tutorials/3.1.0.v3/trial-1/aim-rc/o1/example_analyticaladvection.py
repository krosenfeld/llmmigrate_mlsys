"""
To run this code, ensure you have the Parcels library installed (e.g. via
    pip install parcels
or from https://github.com/OceanParcels/parcels). Then execute
    python this_script.py
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """Create a FieldSet for a radial rotation flow on a C-grid."""
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    # Prepare arrays of velocity and radius
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        # Returns radius and angle for given (x=ln, y=lt)
        r = np.sqrt(ln**2 + lt**2)
        phi = np.arctan2(ln, lt)  # NB: swapped order for a radial rotation
        return r, phi

    # Rotational velocity
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Note that on a C-grid, U is located at (j, i + 0.5), V at (j + 0.5, i)
    # so we shift the coordinate for each to mimic that staggering
    for i in range(lon.size):
        for j in range(lat.size):
            # Radius at center
            r_c, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_c

            # Velocity V is on the grid shifted in x
            r_left, phi_left = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_left * np.sin(phi_left)

            # Velocity U is on the grid shifted in y
            r_down, phi_down = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_down * np.cos(phi_down)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Create a double gyre FieldSet as in Froyland and Padberg (2009)."""
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    # Create velocity for each time, lat, lon on a C-grid
    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t, time in enumerate(times):
                f = delta * np.sin(omega * time) * (x_c**2) + (1 - 2 * delta * np.sin(omega * time)) * x_c
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_c)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * y_c)
                    * (2 * delta * np.sin(omega * time) * x_c + 1 - 2 * delta * np.sin(omega * time))
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = (times.size == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field as implemented in Hadjighasem et al. 2017 (doi: 10.1063/1.4982720).
    """
    # constants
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

    # domain size
    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[1] - lon[0], lat[1] - lat[0]
    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # optional extra field

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t, time in enumerate(times):
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x_c)
                F2 = f2 * np.exp(1j * k2 * x_c)
                F3 = f3 * np.exp(1j * k3 * x_c)
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                U[t, j, i] = (
                    U0 / np.cosh(y_c / L) ** 2
                    + 2 * U0 * np.sinh(y_c / L) / np.cosh(y_c / L) ** 3 * G
                )
                V[t, j, i] = U0 * L * (1.0 / np.cosh(y_c / L)) ** 2 * G_x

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
    """Kernel to update the 'radius' variable from the Field R."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def ZonalBC(particle, fieldset, time):
    """Kernel to impose periodic boundary condition in the zonal direction."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


class MyParticle(parcels.ScipyParticle):
    """Custom Particle class with an extra radius variable."""
    # Pre-generate a fieldset for initialization of radius_start
    fieldsetRR = radialrotation_fieldset()

    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def main(args=None):
    """Main function to run examples of radial rotation, double gyre, and Bickley jet."""
    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    # Create one particle in MyParticle class
    pset = parcels.ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0
    )

    # Use an 'Analytical' advection approach in a single large time step:
    # Replace dt=np.inf with a single-step dt that equals runtime
    # Here we do 24 hours in one step
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=timedelta(hours=24),
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Construct initial conditions in a grid
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(
        fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y
    )

    # Single-step analytical advection for entire 3 time units
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=timedelta(days=3),
        runtime=timedelta(days=3),
    )

    # Compare with multi-step RK4 advection
    psetRK4 = parcels.ParticleSet(
        fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y
    )
    # dt=0.01 time units => 0.01 day = 14.4 minutes, total 3 days
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=timedelta(days=0.01),
        runtime=timedelta(days=3),
    )

    # Plot end positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: Comparing RK4 and Analytical")
    plt.show()

    # 3) Bickley Jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Meshgrid of particles
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # Single-step advection plus boundary condition
    psetAA = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0
    )
    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=timedelta(days=1),     # single-step for 1 day
        runtime=timedelta(days=1),
    )

    # Compare to multi-step RK4
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare end positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: Comparing RK4 and Analytical with Zonal BC")
    plt.show()


if __name__ == "__main__":
    main()