import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """Create a C-grid velocity field that rotates particles around the origin."""
    # Coordinates of the test fieldset (on C-grid in meters)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays for velocity (U, V) and radius (R)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(xx, yy):
        """Return radius and angle (in radians) for coordinates (xx, yy)."""
        return np.sqrt(xx**2 + yy**2), np.arctan2(xx, yy)

    # Angular velocity for one full rotation per day
    omega = 2 * np.pi / delta(days=1).total_seconds()

    # Fill the velocity fields on a C-grid
    for i in range(lon.size):
        for j in range(lat.size):
            r_midV, phi_midV = calc_r_phi(lon[i] - dx / 2, lat[j])      # mid-point for V
            r_midU, phi_midU = calc_r_phi(lon[i], lat[j] - dy / 2)      # mid-point for U
            R[j, i] = np.sqrt(lon[i] ** 2 + lat[j] ** 2)                # radial distance at cell center

            # V is oriented tangentially (-r * sin φ * ω)
            V[j, i] = -omega * r_midV * np.sin(phi_midV)
            # U is oriented tangentially ( r * cos φ * ω )
            U[j, i] = omega * r_midU * np.cos(phi_midU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")

    # Indicate that the velocity fields are defined on a C-grid
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double gyre velocity field on a C-grid.
    Implemented following Froyland and Padberg (2009).
    """
    A = 0.25
    delta_gyre = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    # Fill velocity fields
    for i in range(lon.size):
        for j in range(lat.size):
            # midpoints for c-grid
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = (
                    delta_gyre * np.sin(omega * time) * x1**2
                    + (1 - 2 * delta_gyre * np.sin(omega * time)) * x1
                )
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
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
    Implemented on a C-grid.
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

    # domain size: in the x-direction ~ π * r0, y-direction ~ 7000 m
    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)  # optional

    # Fill velocity fields
    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                # Complex exponent approach
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                # U and V from the Bickley Jet equations
                U[t, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2.0 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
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
    """Kernel to update the particle's 'radius' from the fieldset's R field."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle class, storing a 'radius' and an
    initial 'radius_start' from a reference fieldset (here radialrotation_fieldset).
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """Simple kernel for periodic boundary conditions in the zonal direction."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Demonstration with the radial-rotation FieldSet
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    # Here we combine the custom UpdateR kernel with the AdvectionAnalytical kernel
    # in a single call; note we wrap AdvectionAnalytical in pset.Kernel for composition
    pset.execute(
        pset.Kernel(UpdateR) + pset.Kernel(parcels.AdvectionAnalytical),
        runtime=delta(hours=24),
        dt=np.inf,  # Means that we do one single step, as AdvectionAnalytical is an exact integrator for c-grids
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre demonstration
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # Using AdvectionAnalytical
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        psetAA.Kernel(parcels.AdvectionAnalytical),
        dt=np.inf,
        runtime=3,  # 3 units of time in the double gyre reference
    )

    # Using RK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,    # a small dt for numeric integration with RK4
        runtime=3,
    )

    # Compare the end positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: RK4 vs Analytical")
    plt.show()

    # 3) Bickley Jet demonstration
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particles on Bickley Jet at t=0
    X_bj, Y_bj = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_bj, lat=Y_bj, time=0
    )

    # AdvectionAnalytical + periodic BC
    psetAA_bj.execute(
        psetAA_bj.Kernel(parcels.AdvectionAnalytical) + psetAA_bj.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # Compare with RK4
    psetRK4_bj = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.JITParticle, lon=X_bj, lat=Y_bj, time=0
    )
    psetRK4_bj.execute(
        psetRK4_bj.Kernel(parcels.AdvectionRK4) + psetRK4_bj.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    # Plot final positions for comparison
    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: RK4 vs Analytical (with periodic BC)")
    plt.show()


if __name__ == "__main__":
    main()