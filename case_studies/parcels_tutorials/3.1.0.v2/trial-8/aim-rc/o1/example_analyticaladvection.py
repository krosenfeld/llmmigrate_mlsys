import numpy as np
import parcels
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Constructs a 2D "radial rotation" FieldSet on a C-grid.
    Coordinates are in meters, and the velocity field rotates
    fluid parcels in a circular motion.

    Parameters
    ----------
    xdim : int
        Horizontal dimension of the generated FieldSet
    ydim : int
        Vertical dimension of the generated FieldSet

    Returns
    -------
    parcels.FieldSet
        A FieldSet with fields U, V (the velocity components)
        and R (the radius from the center).
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    # Define arrays for U, V, and R
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    def calc_r_phi(xval, yval):
        """Compute radius and polar angle (phi) from center."""
        radius = np.sqrt(xval**2 + yval**2)
        phi = np.arctan2(xval, yval)  # note swapped xval,yval for correct orientation
        return radius, phi

    # Rotational speed, one full rotation per day
    omega = 2 * np.pi / delta(days=1).total_seconds()

    for i in range(xdim):
        for j in range(ydim):
            r, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

    # On a C-grid, V is defined at the corners shifted in the x direction,
    # and U is defined at the corners shifted in the y direction.
    # In the loops below, we shift for U, V calculations accordingly.
    for i in range(xdim):
        for j in range(ydim):
            # For V (meridional), shift in x
            xloc_v = lon[i] - dx / 2.0
            yloc_v = lat[j]
            r_v, phi_v = calc_r_phi(xloc_v, yloc_v)
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # For U (zonal), shift in y
            xloc_u = lon[i]
            yloc_u = lat[j] - dy / 2.0
            r_u, phi_u = calc_r_phi(xloc_u, yloc_u)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Constructs a time-varying "double gyre" FieldSet on a C-grid.
    Velocity is defined using the streamfunction approach in:
    Froyland and Padberg (2009),
    10.1016/j.physd.2009.03.002.

    Parameters
    ----------
    times : 1D array-like
        Array of time instants at which velocity is defined.
    xdim : int
        Horizontal dimension of the generated FieldSet
    ydim : int
        Vertical dimension of the generated FieldSet

    Returns
    -------
    parcels.FieldSet
    """
    A = 0.25
    delta_gyre = 0.25
    omega = 2 * np.pi
    a, b = 2.0, 1.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for t_idx, t_val in enumerate(times):
        for i in range(xdim):
            for j in range(ydim):
                x_mid = lon[i] - dx / 2.0
                y_mid = lat[j] - dy / 2.0
                f = (
                    delta_gyre * np.sin(omega * t_val) * x_mid**2
                    + (1 - 2 * delta_gyre * np.sin(omega * t_val)) * x_mid
                )
                U[t_idx, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_mid)
                dfdx = (
                    2 * delta_gyre * np.sin(omega * t_val) * x_mid
                    + 1
                    - 2 * delta_gyre * np.sin(omega * t_val)
                )
                V[t_idx, j, i] = (
                    np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_mid) * dfdx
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
    Constructs a time-varying "Bickley Jet" FieldSet on a C-grid,
    following Hadjighasem et al. (2017), 10.1063/1.4982720.

    Parameters
    ----------
    times : 1D array-like
        Time array, typically in seconds for the exponential factor.
    xdim : int
        Horizontal dimension of the generated FieldSet
    ydim : int
        Vertical dimension of the generated FieldSet

    Returns
    -------
    parcels.FieldSet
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

    a = np.pi * r0  # domain size in x
    b = 7000.0      # domain size in y
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2.0, b / 2.0, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    P = np.zeros((len(times), ydim, xdim), dtype=np.float32)  # included for completeness

    for t_idx, t_val in enumerate(times):
        # Precompute exponent factors for better performance
        f1 = eps1 * np.exp(-1j * k1 * c1 * t_val)
        f2 = eps2 * np.exp(-1j * k2 * c2 * t_val)
        f3 = eps3 * np.exp(-1j * k3 * c3 * t_val)
        for i in range(xdim):
            for j in range(ydim):
                x_mid = lon[i] - dx / 2.0
                y_mid = lat[j] - dy / 2.0
                F1 = f1 * np.exp(1j * k1 * x_mid)
                F2 = f2 * np.exp(1j * k2 * x_mid)
                F3 = f3 * np.exp(1j * k3 * x_mid)
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                # Jet shape in y
                sech2 = 1.0 / np.cosh(y_mid / L) ** 2
                sech3 = 1.0 / np.cosh(y_mid / L) ** 3
                sinh_y = np.sinh(y_mid / L)

                U[t_idx, j, i] = U0 * sech2 + 2 * U0 * sinh_y * sech3 * G
                V[t_idx, j, i] = U0 * L * sech2 * G_x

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
    Kernel that updates the 'radius' variable of each particle based on the
    R Field at the current location (and time, if relevant).
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def initRadiusStart(particle, fieldset, time):
    """
    Kernel to initialize each particle's 'radius_start' once at the beginning of its simulation.
    """
    if particle.time == 0:
        particle.radius_start = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle class to store radius values for the radial rotation test.
    """
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)


def ZonalBC(particle, fieldset, time):
    """
    Kernel to impose periodic boundary conditions in the zonal (East-West) direction.
    If a particle crosses the western boundary, it is displaced to the eastern boundary, and vice versa.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    """
    Main function that:
    1) Demonstrates advection in a radial rotation field.
    2) Demonstrates double gyre advection with both an analytical solver and RK4.
    3) Demonstrates Bickley Jet flow with periodic boundary conditions.
    """
    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()
    psetRR = parcels.ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=0
    )
    # Initialize radius_start for psetRR
    init_kernel = psetRR.Kernel(initRadiusStart)
    # Combine the initialization kernel, UpdateR kernel, and AdvectionAnalytical
    kernels = init_kernel + parcels.AdvectionAnalytical + psetRR.Kernel(UpdateR)
    psetRR.execute(kernels, runtime=delta(hours=24), dt=np.inf)
    print(f"Particle radius at start of run: {psetRR[0].radius_start}")
    print(f"Particle radius at end of run:   {psetRR[0].radius}")
    print(f"Change in Particle radius:       {psetRR[0].radius - psetRR[0].radius_start}")

    # 2) Double-gyre example
    times = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=times)

    # Define grid of initial particle positions
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # AdvectionAnalytical
    psetAA = parcels.ParticleSet(
        fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y
    )
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # RK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Plot comparison for double gyre
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: RK4 vs Analytical Advection")
    plt.legend()
    plt.show()

    # 3) Bickley Jet example (with periodic boundary condition)
    day_in_sec = 86400.0
    timesBJ = np.arange(0, 1.1, 0.1) * day_in_sec
    fieldsetBJ = bickleyjet_fieldset(times=timesBJ)

    # Add constants for periodic boundaries
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particles: small band in y, wide band in x
    X_BJ, Y_BJ = np.meshgrid(
        np.arange(0, 19900, 100), np.arange(-100.0, 100.0, 100.0)
    )

    # AdvectionAnalytical with a ZonalBC kernel
    psetAA_BJ = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_BJ, lat=Y_BJ, time=0
    )
    psetAA_BJ.execute(
        parcels.AdvectionAnalytical + psetAA_BJ.Kernel(ZonalBC), dt=np.inf, runtime=delta(days=1)
    )

    # RK4 with ZonalBC
    psetRK4_BJ = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.JITParticle, lon=X_BJ, lat=Y_BJ, time=0
    )
    psetRK4_BJ.execute(
        parcels.AdvectionRK4 + psetRK4_BJ.Kernel(ZonalBC), dt=delta(minutes=5), runtime=delta(days=1)
    )

    # Compare end points from the two runs
    plt.figure()
    plt.plot(psetRK4_BJ.lon, psetRK4_BJ.lat, "r.", label="RK4")
    plt.plot(psetAA_BJ.lon, psetAA_BJ.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: RK4 vs Analytical Advection with Periodic BC")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()