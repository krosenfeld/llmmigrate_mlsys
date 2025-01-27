import numpy as np
import parcels
import matplotlib.pyplot as plt
from datetime import timedelta as delta


def radialrotation_fieldset(xdim=201, ydim=201):
    """Create a velocity field representing a radial rotation on a C-grid.

    Parameters
    ----------
    xdim : int
        Number of grid points in the x (zonal) direction.
    ydim : int
        Number of grid points in the y (meridional) direction.

    Returns
    -------
    parcels.FieldSet
        A FieldSet containing U, V, and R fields with C-grid velocity handling.
    """
    # Domain size (square, 2D, centered at (0,0) in meters)
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    # For a C-grid, use half a grid step offset to mimic cell faces
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    # Prepare empty fields
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    # Angular velocity: 1 revolution/day
    omega = 2 * np.pi / delta(days=1).total_seconds()

    # Helper function for radius/angle
    def calc_r_phi(xpos, ypos):
        # phi is angle with respect to the y-axis for convenience
        return np.sqrt(xpos**2 + ypos**2), np.arctan2(xpos, ypos)

    # Fill in velocity fields in a C-grid manner
    for i in range(xdim):
        for j in range(ydim):
            r_center, phi_center = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_center

            # V-locations on a C-grid: shift x by half a cell
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2.0, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # U-locations on a C-grid: shift y by half a cell
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2.0)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}

    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Create a Double Gyre velocity field, using a C-grid approach.

    Parameters
    ----------
    times : array-like
        Array of time values (floats or ints), typically in days or seconds.
    xdim : int
        Number of longitude grid points.
    ydim : int
        Number of latitude grid points.

    Returns
    -------
    parcels.FieldSet
        A FieldSet containing time-dependent U and V for a Double Gyre flow.
    """
    A = 0.25
    delta_gyre = 0.25
    omega = 2 * np.pi

    # Domain in x: [0, 2], y: [0, 1]
    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx = lon[2] - lon[1] if xdim > 2 else lon[1] - lon[0]
    dy = lat[2] - lat[1] if ydim > 2 else lat[1] - lat[0]

    # 3D arrays: time, lat, lon
    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for t_index, time in enumerate(times):
        # Evaluate the time-dependent terms
        st = np.sin(omega * time)
        for i in range(xdim):
            x1 = lon[i] - dx / 2.0
            for j in range(ydim):
                x2 = lat[j] - dy / 2.0

                # f, partial derivative, etc.
                f = delta_gyre * st * x1**2 + (1 - 2 * delta_gyre * st) * x1
                dfdx = 2 * delta_gyre * st * x1 + (1 - 2 * delta_gyre * st)

                U[t_index, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t_index, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * dfdx
                )

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}

    # If only one time-step, we should allow extrapolation so that it is valid
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data,
        dimensions,
        mesh="flat",
        allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """Create a Bickley jet flow field, using a notionally C-grid approach.

    Based on Hadjighasem et al., 2017 (DOI: 10.1063/1.4982720).

    Parameters
    ----------
    times : array-like
        Array of time values (floats or ints), typically in seconds (e.g., time * 86400).
    xdim : int
        Number of longitude grid points.
    ydim : int
        Number of latitude grid points.

    Returns
    -------
    parcels.FieldSet
        A FieldSet containing time-dependent U, V, P fields for a Bickley Jet flow.
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    # Wavenumbers
    k1 = 2.0 * 1.0 / r0
    k2 = 2.0 * 2.0 / r0
    k3 = 2.0 * 3.0 / r0
    # Epsilons
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    # Domain size
    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx = lon[2] - lon[1] if xdim > 2 else lon[1] - lon[0]
    dy = lat[2] - lat[1] if ydim > 2 else lat[1] - lat[0]

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    P = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for t_index, time in enumerate(times):
        # time in seconds
        f1 = eps1 * np.exp(-1j * k1 * c1 * time)
        f2 = eps2 * np.exp(-1j * k2 * c2 * time)
        f3 = eps3 * np.exp(-1j * k3 * c3 * time)

        for i in range(xdim):
            x_loc = lon[i] - dx / 2.0
            for j in range(ydim):
                y_loc = lat[j] - dy / 2.0

                # Evaluate exponentials
                F1 = f1 * np.exp(1j * k1 * x_loc)
                F2 = f2 * np.exp(1j * k2 * x_loc)
                F3 = f3 * np.exp(1j * k3 * x_loc)

                # Summations
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                # Velocity fields
                sech2 = 1.0 / np.cosh(y_loc / L) ** 2
                U[t_index, j, i] = U0 * sech2 + 2.0 * U0 * np.sinh(y_loc / L) * (sech2 / np.cosh(y_loc / L)) * G
                V[t_index, j, i] = U0 * L * sech2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"time": times, "lat": lat, "lon": lon}

    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data,
        dimensions,
        mesh="flat",
        allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """Kernel function to update the particle's radius."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """Custom particle used in the radial rotation example.

    This particle has:
    - a 'radius' variable, updated via UpdateR kernel
    - a 'radius_start' variable that reads the R field at initialization
    """
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """Periodic boundary condition kernel in the zonal direction."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    """Run three different flow setups (Radial Rotation, Double gyre, Bickley Jet)
    to illustrate Parcels usage with c-grid velocities, time-varying flows, and
    periodic boundary conditions.
    """

    # 1) Radial rotation test
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(
        fieldset=fieldsetRR,
        pclass=MyParticle,
        lon=0,
        lat=4000,
        time=0
    )

    # Execute with `AdvectionAnalytical` – use dt=np.inf for a single-step solution
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre test
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))
    # Create mesh of starting points
    X_dg, Y_dg = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X_dg, lat=Y_dg)
    # Single-step solution with AdvectionAnalytical
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # Now compare with a standard AdvectionRK4 approach
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X_dg, lat=Y_dg)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: End positions after 3 time units")
    plt.legend()
    plt.show()

    # 3) Bickley jet test
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a halo for periodic BCs in the zonal direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Initialize a set of particles
    X_bj, Y_bj = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_bj, lat=Y_bj, time=0)

    # Single-step with AdvectionAnalytical + ZonalBC
    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1)
    )

    # Compare with AdvectionRK4
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X_bj, lat=Y_bj)
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1)
    )

    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: End positions after 1 day")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()