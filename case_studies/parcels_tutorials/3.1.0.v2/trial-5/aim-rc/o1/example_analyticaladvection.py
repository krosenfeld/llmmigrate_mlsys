import parcels
import numpy as np
import math
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a radial rotation fieldset on a C-grid in meters.

    Domain: -a/2 <= x <= a/2, -b/2 <= y <= b/2
    with a = b = 20000 (20km by 20km).
    The field is rotating such that particles at the center remain still,
    while those away from the center rotate in a circular path.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    # Define arrays U, V (C-grid velocities) and R (radius)
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    def calc_r_phi(xval, yval):
        r_ = np.sqrt(xval * xval + yval * yval)
        phi_ = math.atan2(xval, yval)  # note swapped x/y for definition
        return r_, phi_

    # One full rotation in 1 day
    omega = 2 * np.pi / delta(days=1).total_seconds()

    # Fill fields on a C-grid staggering
    for i in range(xdim):
        for j in range(ydim):
            # Radius at cell center
            r_center, _ = calc_r_phi(lon[i], lat[j])
            R[j, i] = r_center

            # V-locations offset in x by dx/2
            r_left, phi_left = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_left * math.sin(phi_left)

            # U-locations offset in y by dy/2
            r_down, phi_down = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_down * math.cos(phi_down)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Since this is a velocity on a C-grid:
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double gyre velocity field on a C-grid, following the approach
    by Froyland and Padberg (2009).
    """
    A = 0.25
    delta_ = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_mid = lon[i] - dx / 2
            y_mid = lat[j] - dy / 2
            for tidx, tval in enumerate(times):
                f = (delta_ * np.sin(omega * tval) * x_mid * x_mid
                     + (1 - 2 * delta_ * np.sin(omega * tval)) * x_mid)
                U[tidx, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_mid)
                V[tidx, j, i] = (np.pi * A * np.cos(np.pi * f)
                                 * np.sin(np.pi * y_mid)
                                 * (2 * delta_ * np.sin(omega * tval) * x_mid
                                    + 1 - 2 * delta_ * np.sin(omega * tval)))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    # If there's only 1 time, allow extrapolation so no error is thrown
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field as in Hadjighasem et al. (2017).
    Domain in x is [0, pi*r0], in y is [-b/2, b/2].
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0

    # wave numbers
    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0

    # wave amplitudes
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3

    # wave speeds
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((math.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a = np.pi * r0
    b = 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            x_mid = lon[i] - dx / 2
            y_mid = lat[j] - dy / 2
            for tidx, tval in enumerate(times):
                # time exponent factors
                f1 = eps1 * np.exp(-1j * k1 * c1 * tval)
                f2 = eps2 * np.exp(-1j * k2 * c2 * tval)
                f3 = eps3 * np.exp(-1j * k3 * c3 * tval)
                F1 = f1 * np.exp(1j * k1 * x_mid)
                F2 = f2 * np.exp(1j * k2 * x_mid)
                F3 = f3 * np.exp(1j * k3 * x_mid)

                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                U[tidx, j, i] = (U0 / (np.cosh(y_mid / L) ** 2)
                                 + 2 * U0 * np.sinh(y_mid / L) / (np.cosh(y_mid / L) ** 3) * G)
                V[tidx, j, i] = U0 * L * (1.0 / np.cosh(y_mid / L)) ** 2 * G_x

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
    Kernel that updates the 'radius' Variable of a particle
    to match the field R at its current location.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def init_radius_start(particle, fieldset, time):
    """
    One-time kernel to initialize a particle's 'radius_start'
    from the R field at the first timestep.
    """
    if particle.radius_start == 0.0:
        particle.radius_start = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle class storing radius and radius_start.
    """
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)


def ZonalBC(particle, fieldset, time):
    """
    Kernel to apply periodic boundary conditions in the zonal (x) direction.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    """
    Main function showcasing:
      1) Radial rotation fieldset and custom Particle variable usage
      2) Double gyre fieldset with Analytical vs. RK4 advection
      3) Bickley jet with periodic BC in zonal direction
    """
    # 1) Radial rotation:
    fieldsetRR = radialrotation_fieldset()

    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=0)
    # Initialize radius_start, then update radius on each advection step
    pset.execute(
        pset.Kernel(init_radius_start) +
        pset.Kernel(UpdateR) +
        parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:       {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double gyre fieldset for 3 time units (0 -> 3 in 0.1 steps):
    timesDG = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=timesDG)

    # Mesh a grid of initial starting points
    Xdg, Ydg = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # - Analytical approach
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=Xdg, lat=Ydg)
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # - RK4 approach
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=Xdg, lat=Ydg)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.title("Double Gyre: end positions of RK4 vs Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet fieldset for 1 day (0->1)*86400 in steps of 0.1*86400
    timesBJ = np.arange(0, 1.1, 0.1) * 86400
    fieldsetBJ = bickleyjet_fieldset(times=timesBJ)

    # Periodic halo in the zonal direction
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Mesh some initial positions
    Xbj, Ybj = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # - Analytical approach
    psetAA_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xbj, lat=Ybj)
    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    # - RK4 approach
    psetRK4_bj = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xbj, lat=Ybj)
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: end positions of RK4 vs Analytical")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
