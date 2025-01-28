
import numpy as np
import matplotlib.pyplot as plt
import parcels
from datetime import timedelta as delta


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a 2D FieldSet that describes a rotational velocity field centered
    around (lon=0, lat=0), on a C-grid. The reference field R is the radius
    from the center.
    """
    # Grid domain in meters
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Prepare data arrays
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    def calc_r_phi(x_coord, y_coord):
        r = np.sqrt(x_coord**2 + y_coord**2)
        phi = np.arctan2(x_coord, y_coord)  # Note the inversion for definitions
        return r, phi

    # One day rotation: define angular velocity
    omega = 2.0 * np.pi / delta(days=1).total_seconds()

    # Fill in velocity and radius
    for i in range(xdim):
        for j in range(ydim):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            # V on C-grid offset in x-direction
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)
            # U on C-grid offset in y-direction
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}

    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a double-gyre FieldSet on a C-grid, following
    Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002

    times: Array of time points (in whatever time unit Parcels internally uses).
    xdim, ydim: Spatial resolutions in x and y directions.
    """
    A = 0.25
    delta_param = 0.25
    omega = 2 * np.pi

    # Domain size
    a, b = 2.0, 1.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Prepare data arrays, shape (time, lat, lon)
    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2.0
            y_c = lat[j] - dy / 2.0
            for t_ind, t_val in enumerate(times):
                # Double gyre functions
                f = delta_param * np.sin(omega * t_val) * x_c**2 + \
                    (1 - 2 * delta_param * np.sin(omega * t_val)) * x_c

                U[t_ind, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_c)
                V[t_ind, j, i] = np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_c) * \
                    (2 * delta_param * np.sin(omega * t_val) * x_c + 1 - 2 * delta_param * np.sin(omega * t_val))

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    # If only one time slice, allow extrapolation
    allow_time_extrapolation = (len(times) == 1)

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field, as per Hadjighasem et al. (2017), 
    10.1063/1.4982720. On a C-grid. The domain here is an example 
    with approximate scaling for demonstration.
    """
    # Constants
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

    # Domain size
    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    P = np.zeros((len(times), ydim, xdim), dtype=np.float32)  # Unused placeholder

    for i in range(xdim):
        for j in range(ydim):
            x_c = lon[i] - dx / 2.0
            y_c = lat[j] - dy / 2.0
            for t_ind, time_val in enumerate(times):
                # Complex exponentials
                f1 = eps1 * np.exp(-1j * k1 * c1 * time_val)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time_val)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time_val)
                F1 = f1 * np.exp(1j * k1 * x_c)
                F2 = f2 * np.exp(1j * k2 * x_c)
                F3 = f3 * np.exp(1j * k3 * x_c)

                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                # Velocity components
                U[t_ind, j, i] = (U0 / np.cosh(y_c / L) ** 2) + \
                                 (2.0 * U0 * np.sinh(y_c / L) / (np.cosh(y_c / L) ** 3)) * G
                V[t_ind, j, i] = U0 * L * (1.0 / np.cosh(y_c / L))**2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    # If only one time slice, allow extrapolation
    allow_time_extrapolation = (len(times) == 1)

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel that updates the particle 'radius' variable by sampling the
    'R' field at the particle's location.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom Particle with two extra Variables:
     - radius: the instantaneous radius from center
     - radius_start: the initial radius (sampled from the field at initialization)
    """
    # Build the radial rotation fieldset once here, to use as initial
    fieldsetRR = radialrotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Simple kernel for periodic BC in zonal direction. 
    If the particle leaves the domain, it is wrapped around.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    """
    Main execution function showcasing:

      1) The radial rotation field and usage of a custom UpdateR kernel.
      2) The double-gyre field with AdvectionAnalytical vs. AdvectionRK4.
      3) The Bickley Jet field with both periodic halo usage and a 
         ZonalBC kernel for demonstration of consistent boundary conditions.
    """
    # 1) Radial Rotation Field
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(
        fieldsetRR, pclass=MyParticle, lon=0.0, lat=4000.0, time=0.0
    )

    # AdvectionAnalytical in radial rotation for exactly 1 day
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,  # Single-step integration
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")
    print("----------------------------------------------------------")

    # 2) Double Gyre Field
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))  # e.g., 0 to 3 in steps of 0.1
    X, Y = np.meshgrid(
        np.arange(0.15, 1.85, 0.1),
        np.arange(0.15, 0.85, 0.1)
    )

    # AdvectionAnalytical
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3.0)

    # AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3.0)

    # Visual comparison
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4 end")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical end")
    plt.legend()
    plt.title("Double Gyre: RK4 vs. Analytical Advection")
    plt.show()

    print("----------------------------------------------------------")

    # 3) Bickley Jet Field
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo and define constants to do wrap-around
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X_b, Y_b = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # AdvectionAnalytical with kernel for BC
    psetAA_BJ = parcels.ParticleSet(
        fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_b, lat=Y_b, time=0
    )
    psetAA_BJ.execute(
        parcels.AdvectionAnalytical + psetAA_BJ.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # AdvectionRK4 with kernel for BC
    psetRK4_BJ = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X_b, lat=Y_b)
    psetRK4_BJ.execute(
        parcels.AdvectionRK4 + psetRK4_BJ.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    # Visual comparison
    plt.figure()
    plt.plot(psetRK4_BJ.lon, psetRK4_BJ.lat, "r.", label="RK4 end")
    plt.plot(psetAA_BJ.lon, psetAA_BJ.lat, "b.", label="Analytical end")
    plt.legend()
    plt.title("Bickley Jet: RK4 vs. Analytical Advection")
    plt.show()


if __name__ == "__main__":
    main()