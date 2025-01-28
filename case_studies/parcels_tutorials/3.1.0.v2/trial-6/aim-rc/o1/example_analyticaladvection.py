import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta

import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a radial-rotation FieldSet on a C-grid, with an angular velocity of 2π/1 day.
    The domain is square in the range [-a/2, a/2] x [-b/2, b/2].
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    # Define arrays: radius R, and velocity components U, V
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    def calc_r_phi(ln, lt):
        """Return radius and angle (phi) for the given (ln, lt)."""
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    omega = 2.0 * np.pi / delta(days=1).total_seconds()  # 2π per day

    for i in range(xdim):
        for j in range(ydim):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # For C-grid velocities, shift by half a grid cell in the other dimension
            rV, phiV = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * rV * np.sin(phiV)

            rU, phiU = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * rU * np.cos(phiU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Use C-grid velocity interpolation methods
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a Double Gyre FieldSet on a C-grid, as in:
    Froyland and Padberg (2009), Physica D: Nonlinear Phenomena, 10.1016/j.physd.2009.03.002

    A and delta define amplitude and time-dependence. The domain is [0,2] x [0,1].
    The times array determines the temporal dimension.
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t_ind, t_val in enumerate(times):
                f = (delta * np.sin(omega * t_val) * x_c**2
                     + (1 - 2 * delta * np.sin(omega * t_val)) * x_c)
                U[t_ind, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_c)
                V[t_ind, j, i] = (np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_c)
                                  * (2 * delta * np.sin(omega * t_val) * x_c
                                     + 1 - 2 * delta * np.sin(omega * t_val)))

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}

    # If times array has length 1, allow single_time extrapolation
    allow_time_extrapolation = (len(times) == 1)
    fieldset = parcels.FieldSet.from_data(data, dimensions,
                                          mesh="flat",
                                          allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Create a Bickley Jet FieldSet on a C-grid, as in:
    Hadjighasem et al. (2017), Physics of Fluids, 10.1063/1.4982720
    Domain is x in [0, π*r0] and y in [-b/2, b/2].
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0

    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # Not used, but kept for structure

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t_ind, t_val in enumerate(times):
                # Complex exponent terms
                f1 = eps1 * np.exp(-1j * k1 * c1 * t_val) * np.exp(1j * k1 * x_c)
                f2 = eps2 * np.exp(-1j * k2 * c2 * t_val) * np.exp(1j * k2 * x_c)
                f3 = eps3 * np.exp(-1j * k3 * c3 * t_val) * np.exp(1j * k3 * x_c)

                sum_f = f1 + f2 + f3
                sum_fx = (1j * k1 * f1) + (1j * k2 * f2) + (1j * k3 * f3)

                G = np.real(sum_f)
                Gx = np.real(sum_fx)

                sech_sqr = 1.0 / np.cosh(y_c / L) ** 2
                # Bickley Jet velocity expressions
                U[t_ind, j, i] = U0 * sech_sqr + 2 * U0 * np.sinh(y_c / L) * (sech_sqr / np.cosh(y_c / L)) * G
                V[t_ind, j, i] = U0 * L * sech_sqr * Gx

    data = {"U": U, "V": V, "P": P}
    dimensions = {"time": times, "lat": lat, "lon": lon}

    allow_time_extrapolation = (len(times) == 1)
    fieldset = parcels.FieldSet.from_data(data, dimensions,
                                          mesh="flat",
                                          allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel to update the radius of a particle using the
    'R' field from the radialrotation_fieldset.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle that keeps track of radius from the radialrotation field.
    """
    # Build or fetch a consistent radial-rotation fieldset for variable initialization
    fieldsetRR = radialrotation_fieldset()

    # Variables
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32,
                                    initial=fieldsetRR.R)  # Evaluate R at initial location


def ZonalBC(particle, fieldset, time):
    """
    Kernel to enforce periodic boundary conditions in the zonal (longitude/x) direction.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    # 1) Radial Rotation example
    fieldsetRR = radialrotation_fieldset()

    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)
    # Single-step integration from 0 to 24 hours with AdvectionAnalytical
    single_step = delta(hours=24).total_seconds()
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),   # total simulation time
        dt=single_step             # single-step approach for AdvectionAnalytical
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    dg_times = np.arange(0, 3.1, 0.1)  # dimensionless time from 0..3 in steps of 0.1
    fieldsetDG = doublegyre_fieldset(times=dg_times)

    # (a) AdvectionAnalytical with a single step from t=0..3
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=3.0,        # single-step from t=0 to t=3
        runtime=3.0    # total dimensionless time
    )

    # (b) AdvectionRK4 with smaller steps
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,   # 0.01 time units per step
        runtime=3  # dimensionless time
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: End locations with RK4 vs Analytical Advection")
    plt.show()

    # 3) Bickley Jet example
    # times near 1 day (86400 seconds), in steps of 0.1 days
    bj_times = np.arange(0, 1.1, 0.1) * 86400.0
    fieldsetBJ = bickleyjet_fieldset(times=bj_times)

    # Add zonal halo for periodic BC
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # (a) AdvectionAnalytical
    X_b, Y_b = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_b, lat=Y_b)

    one_day_seconds = delta(days=1).total_seconds()
    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=one_day_seconds,        # single big step from t=0 to t=86400
        runtime=delta(days=1)      # 1 day in total
    )

    # (b) AdvectionRK4
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X_b, lat=Y_b)
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1)
    )

    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: End locations with RK4 vs Analytical Advection")
    plt.show()


if __name__ == "__main__":
    main()