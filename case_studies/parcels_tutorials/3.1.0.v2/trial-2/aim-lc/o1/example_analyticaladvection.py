
import parcels
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a 2D FieldSet on a C-grid that induces a rotational flow around the origin.

    The domain is [-a/2, a/2] x [-b/2, b/2], and the velocity field ensures that
    a particle on the circle of radius r from the origin rotates with period 1 day.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(xx, yy):
        """Helper to convert from Cartesian to polar coords (radius, angle)."""
        return np.sqrt(xx**2 + yy**2), np.arctan2(xx, yy)

    # Rotational frequency for a 1-day period
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            r_ij, phi_ij = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_ij

            # Velocity on a C-grid: for V, sample upwind in x-direction
            # and for U, sample upwind in y-direction
            rV, phiV = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * rV * np.sin(phiV)

            rU, phiU = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * rU * np.cos(phiU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")

    # Indicate that these fields are on a C-grid
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a time-dependent Double Gyre flow on a C-grid, for testing.
    The domain is [0,2] x [0,1], with a default resolution of 51x51 in space.
    """
    A = 0.25
    delta_gyre = 0.25  # renamed local 'delta' -> 'delta_gyre' to avoid overshadowing
    omega = 2 * np.pi

    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t in range(times.size):
                time = times[t]
                f = (delta_gyre * np.sin(omega * time) * x_c**2 +
                     (1.0 - 2.0 * delta_gyre * np.sin(omega * time)) * x_c)
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_c)
                V[t, j, i] = (
                    np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_c) *
                    (2.0 * delta_gyre * np.sin(omega * time) * x_c + 1.0 - 2.0 * delta_gyre * np.sin(omega * time))
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # If there's only 1 time, need to allow time extrapolation
    allow_time_extrapolation = (times.size == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    The Bickley Jet test case, as in Hadjighasem et al (2017).
    This is a prototype for a time-dependent east-west jet with waves.
    Domain: x in [0, π*r0], y in [-3500, 3500].
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1 = 2.0 * 1.0 / r0
    k2 = 2.0 * 2.0 / r0
    k3 = 2.0 * 3.0 / r0
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t in range(times.size):
                time = times[t]

                # complex exponent terms
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)

                F1 = f1 * np.exp(1j * k1 * x_c)
                F2 = f2 * np.exp(1j * k2 * x_c)
                F3 = f3 * np.exp(1j * k3 * x_c)

                # Summation for real part
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                # Bickley Jet velocity
                U[t, j, i] = (U0 / (np.cosh(y_c / L) ** 2) +
                              2.0 * U0 * np.sinh(y_c / L) / (np.cosh(y_c / L) ** 3) * G)
                V[t, j, i] = U0 * L * (1.0 / np.cosh(y_c / L) ** 2) * G_x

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
    """
    Kernel that updates the particle's 'radius' variable using the field 'R'.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example Particle class that holds an initial radius value from the
    radialrotation_fieldset.
    """
    # We store a reference to the radial rotation fieldset so we can
    # initialize 'radius_start' from its R field
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32,
                                   initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel to implement zonal (east-west) periodic boundary conditions.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function that demonstrates:
      1) A radial rotation fieldset with an "Analytical" type kernel.
      2) A Double Gyre fieldset (also run with Analytical kernel vs. RK4).
      3) A Bickley Jet fieldset with zonal periodic boundaries.

    Plots final positions for reference.
    """
    # 1) Radial Rotation
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000.0, time=0)

    # Execute with 'AdvectionAnalytical' kernel for 24 hours in a single step (dt=∞).
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )
    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre
    times_dg = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=times_dg)

    # Place a mesh of particles and run them with 'AdvectionAnalytical'
    X_dg, Y_dg = np.meshgrid(np.arange(0.15, 1.85, 0.1),
                             np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle,
                                 lon=X_dg, lat=Y_dg)

    # Single-step integration from t=0 to t=3 (dimensionless units here), dt=∞
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Compare with RK4 integration
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle,
                                  lon=X_dg, lat=Y_dg)
    # We'll use small dt for time stepping
    psetRK4.execute(parcels.AdvectionRK4,
                    dt=0.01,
                    runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: RK4 vs. Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet
    times_bj = np.arange(0, 1.1, 0.1) * 86400  # in seconds
    fieldsetBJ = bickleyjet_fieldset(times=times_bj)

    # Add halo for zonal periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X_bj, Y_bj = np.meshgrid(np.arange(0, 19900, 100),
                             np.arange(-100, 100, 100))

    # Analytical
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle,
                                    lon=X_bj, lat=Y_bj, time=0)
    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # RK4
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle,
                                     lon=X_bj, lat=Y_bj, time=0)
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: RK4 vs. Analytical, with zonal BC")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
