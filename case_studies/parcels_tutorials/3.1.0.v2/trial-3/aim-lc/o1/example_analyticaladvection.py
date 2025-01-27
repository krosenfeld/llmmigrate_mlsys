
#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta
import parcels

def radialrotation_fieldset(xdim=201, ydim=201):
    """Create a FieldSet for a radial rotation flow on a C-grid.
    The velocity field rotates around the origin, with a 1-day period.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    # Define arrays: U (zonal vel), V (meridional vel), R (radius)
    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(x_coord, y_coord):
        """Compute radial distance r and polar angle φ given cartesian coords."""
        r_ = np.sqrt(x_coord**2 + y_coord**2)
        phi_ = np.arctan2(x_coord, y_coord)
        return r_, phi_

    omega = 2.0 * np.pi / delta(days=1).total_seconds()  # 1-day rotation
    for i in range(lon.size):
        for j in range(lat.size):
            # Save the radius from the center for reference
            r_main, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_main

            # For V, shift grid in x (lon) by half-grid step
            r_v, phi_v = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_v * np.sin(phi_v)

            # For U, shift grid in y (lat) by half-grid step
            r_u, phi_u = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_u * np.cos(phi_u)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Use c-grid interpolation as velocities are stored on cell edges
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """Double gyre field (Froyland and Padberg, 2009).

    times: 1D array of time points (e.g. np.arange(0,3,0.1)).
    xdim, ydim: horizontal grid resolution in x, y directions.
    """
    A = 0.25
    deltax = 0.25
    omega = 2.0 * np.pi

    # Domain size is [0, 2] × [0, 1]
    a, b = 2.0, 1.0
    lon = np.linspace(0.0, a, xdim, dtype=np.float32)
    lat = np.linspace(0.0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t_idx, time_ in enumerate(times):
                f_ = deltax * np.sin(omega * time_) * x1**2 + \
                      (1.0 - 2.0 * deltax * np.sin(omega * time_)) * x1
                U[t_idx, j, i] = -np.pi * A * np.sin(np.pi * f_) * np.cos(np.pi * x2)
                V[t_idx, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f_)
                    * np.sin(np.pi * x2)
                    * (2.0 * deltax * np.sin(omega * time_) * x1 + 1.0 - 2.0 * deltax * np.sin(omega * time_))
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # If there's only 1 time entry, allow time extrapolation so data is not clipped
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """Bickley Jet field from Hadjighasem et al. (2017),
    used for studying Lagrangian coherent structures.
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

    # Domain: x in [0, π*r0], y in [-3500, 3500]
    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0.0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2.0
            x2 = lat[j] - dy / 2.0
            for t_idx, t_val in enumerate(times):
                # Construct traveling wave with exponential amplitude
                f1 = eps1 * np.exp(-1j * k1 * c1 * t_val)
                f2 = eps2 * np.exp(-1j * k2 * c2 * t_val)
                f3 = eps3 * np.exp(-1j * k3 * c3 * t_val)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)

                total_perturb = np.sum([F1, F2, F3])
                total_perturb_dx = np.sum([
                    1j * k1 * F1,
                    1j * k2 * F2,
                    1j * k3 * F3
                ])

                # Real part for velocity
                G = np.real(total_perturb)
                G_x = np.real(total_perturb_dx)

                U[t_idx, j, i] = (
                    U0 / (np.cosh(x2 / L) ** 2)
                    + 2.0 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                )
                V[t_idx, j, i] = U0 * L * (1.0 / np.cosh(x2 / L))**2 * G_x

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
    """Update a particle's radius variable from the R field."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Custom particle type that demonstrates storing a radius (and initial radius)
    from the radial rotation field. This references the same field as in 'radialrotation_fieldset'.
    """
    fieldsetRR = radialrotation_fieldset()  # Preload for the radius_start default
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """Apply periodic zonal boundary conditions."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """Main function to run several demonstrations of c-grid flows with Parcels."""
    # 1) Radial rotation demonstration
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0.0, lat=4000.0, time=0)

    # Here, we combine our custom "UpdateR" with the built-in "AdvectionAnalytical" kernel
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),   # 1 day of rotation
        dt=np.inf                  # (dt is infinite i.e. one single analytical step)
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre demonstration
    fieldsetDG = doublegyre_fieldset(times=np.arange(0.0, 3.1, 0.1))  # total time = 3
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # AdvectionAnalytical
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)
    psetAA.execute(parcels.AdvectionAnalytical, dt=np.inf, runtime=3.0)

    # AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3.0)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: RK4 vs Analytical")
    plt.show()

    # 3) Bickley jet demonstration (with zonal periodic boundary conditions)
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0.0, 1.1, 0.1) * 86400)

    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # AdvectionAnalytical
    Xbj, Ybj = np.meshgrid(np.arange(0.0, 19900.0, 100.0), np.arange(-100.0, 100.0, 100.0))
    psetAA = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xbj, lat=Ybj, time=0)
    psetAA.execute(parcels.AdvectionAnalytical + psetAA.Kernel(ZonalBC),
                   dt=np.inf, runtime=delta(days=1))

    # AdvectionRK4
    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xbj, lat=Ybj)
    psetRK4.execute(parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
                    dt=delta(minutes=5), runtime=delta(days=1))

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: RK4 vs Analytical + Periodic BC")
    plt.show()


if __name__ == "__main__":
    main()
