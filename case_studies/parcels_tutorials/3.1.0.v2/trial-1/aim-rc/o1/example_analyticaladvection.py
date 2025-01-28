
import parcels
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a FieldSet representing a radial rotation field, on a C-grid.
    The rotating flow is centered at (0,0), with a radius up to ~10 km
    (half of 'a' and 'b' in each direction). Each grid cell's velocity
    is determined by distance from the center.
    """
    a = b = 20000  # domain size in meters
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays for velocity (U, V) and radius (R)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        """Return radial distance and angle from center."""
        r = np.sqrt(ln**2 + lt**2)
        phi = np.arctan2(ln, lt)  # note: arctan2(x,y) convention
        return r, phi

    omega = 2 * np.pi / delta(days=1).total_seconds()  # 1-day rotational period

    # Populate velocity and radius fields
    for i in range(lon.size):
        for j in range(lat.size):
            # Radius and angle for outer edges (accounting for C-grid staggering)
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # For V, shift zone by dx/2 in longitude
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # For U, shift zone by dy/2 in latitude
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")

    # Specify that U and V fields use C-grid interpolation
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a FieldSet for the double-gyre flow as in Froyland & Padberg (2009).
    This variant uses a C-grid approach for the velocity calculation.
    """
    A = 0.25
    dlt = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain in (x,y)
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            # Shift x and y for C-grid staggering
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t_id, tval in enumerate(times):
                f = dlt * np.sin(omega * tval) * x_c**2 + \
                    (1 - 2 * dlt * np.sin(omega * tval)) * x_c

                U[t_id, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_c)
                V[t_id, j, i] = (np.pi * A * np.cos(np.pi * f) *
                                 np.sin(np.pi * y_c) *
                                 (2 * dlt * np.sin(omega * tval) * x_c +
                                  1 - 2 * dlt * np.sin(omega * tval)))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # If times has only one element, allow_time_extrapolation must be True
    allow_time_extrapolation = (len(times) == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Construct a Bickley Jet fieldset as in Hadjighasem et al. (2017).
    The domain is pi*r0 in x and ~7,000 m in y, with 1 day as a reference
    timescale for changes.
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    # Wavenumbers
    k1 = 2.0 * 1 / r0
    k2 = 2.0 * 2 / r0
    k3 = 2.0 * 3 / r0
    # Wave amplitudes
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    # Wave speeds
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x_c = lon[i] - dx / 2
            y_c = lat[j] - dy / 2
            for t_id, tval in enumerate(times):
                # Time-dependent exponential factors
                f1 = eps1 * np.exp(-1j * k1 * c1 * tval)
                f2 = eps2 * np.exp(-1j * k2 * c2 * tval)
                f3 = eps3 * np.exp(-1j * k3 * c3 * tval)

                F1 = f1 * np.exp(1j * k1 * x_c)
                F2 = f2 * np.exp(1j * k2 * x_c)
                F3 = f3 * np.exp(1j * k3 * x_c)

                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)

                sech2 = 1.0 / (np.cosh(y_c / L) ** 2)
                tanh_part = np.sinh(y_c / L) / (np.cosh(y_c / L) ** 3)

                # Base eastward velocity plus perturbation
                U[t_id, j, i] = U0 * sech2 + 2.0 * U0 * tanh_part * G
                # Meridional velocity perturbation
                V[t_id, j, i] = U0 * L * (sech2) * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = (len(times) == 1)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """Kernel that updates a particle's 'radius' variable based on the field 'R'."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom particle that tracks the radial distance from center
    (based on the radialrotation_fieldset).
    """
    fieldsetRR = radialrotation_fieldset()  # to provide a default
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    # For demonstration, store the initial radius from the field:
    radius_start = parcels.Variable("radius_start", dtype=np.float32,
                                    initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """Periodic boundary condition in zonal direction."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function demonstrating:
    1) A radial rotation field example.
    2) A Double Gyre example (with Analytic vs. RK4 advection).
    3) A Bickley Jet example (with Analytic vs. RK4 advection + periodic BC).
    """
    # 1) Radial rotation field
    fieldsetRR = radialrotation_fieldset()

    # ParticleSet with a single particle
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    # Evolve the particle for 24h, using a hypothetical 'AdvectionAnalytical' kernel
    pset.execute(pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
                 runtime=delta(hours=24), dt=np.inf)

    print(f"Particle radius at start of run = {pset.radius_start[0]}")
    print(f"Particle radius at end of run   = {pset.radius[0]}")
    print(f"Change in Particle radius      = {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # (a) AdvectionAnalytical
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle,
                                 lon=X, lat=Y)
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3)

    # (b) AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle,
                                  lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Compare the two final results
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: AdvectionRK4 vs. AdvectionAnalytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet example with periodic BC
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add constants to define periodic domain; add halo
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Launch some particles in the jet region
    Xb, Yb = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle,
                                    lon=Xb, lat=Yb, time=0)
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle,
                                     lon=Xb, lat=Yb, time=0)

    # (a) AdvectionAnalytical with periodic BC
    psetAA_bj.execute(parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
                      dt=np.inf, runtime=delta(days=1))

    # (b) AdvectionRK4 with periodic BC
    psetRK4_bj.execute(parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
                       dt=delta(minutes=5), runtime=delta(days=1))

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: RK4 vs. Analytical advection")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
