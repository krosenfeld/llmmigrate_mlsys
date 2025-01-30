###############################################################################
# Refactored code for compatibility with the modern Parcels API, while
# preserving the style, functionality, and structure of the original code.
###############################################################################

import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a FieldSet that implements a radial rotation flow on a C-grid.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    # Helper to convert (lon, lat) -> (radius, phi)
    def calc_r_phi(ln, lt):
        r_ = np.sqrt(ln**2 + lt**2)
        phi_ = np.arctan2(ln, lt)
        return r_, phi_

    # Angular velocity for a 24-hr rotation
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    for i in range(lon.size):
        for j in range(lat.size):
            # Actual grid location is at (i, j)
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # For V, shift grid center half dx in the zonal direction
            r_dx, phi_dx = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_dx * np.sin(phi_dx)

            # For U, shift grid center half dy in the meridional direction
            r_dy, phi_dy = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_dy * np.cos(phi_dy)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a FieldSet for the Double Gyre flow on a C-grid.
    Based on Froyland and Padberg (2009), 10.1016/j.physd.2009.03.002
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2.0, 1.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            # Shift to C-grid face centers
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t, time_ in enumerate(times):
                f = delta * np.sin(omega * time_) * x1**2 + (1 - 2 * delta * np.sin(omega * time_)) * x1
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (2 * delta * np.sin(omega * time_) * x1 + 1 - 2 * delta * np.sin(omega * time_))
                )

    data = {"U": U, "V": V}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Create a FieldSet for the Bickley Jet flow on a C-grid.
    Based on Hadjighasem et al 2017, 10.1063/1.4982720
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

    a, b = np.pi * r0, 7000.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # unused but for consistency

    for i in range(xdim):
        for j in range(ydim):
            # Shift to C-grid face centers
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t, time_ in enumerate(times):
                f1 = eps1 * np.exp(-1j * k1 * c1 * time_)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time_)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time_)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                combined = np.real(np.sum([F1, F2, F3]))
                combined_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))

                U[t, j, i] = U0 / (np.cosh(x2 / L) ** 2) + 2 * U0 * np.sinh(x2 / L) / (
                    np.cosh(x2 / L) ** 3
                ) * combined
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * combined_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"time": times, "lat": lat, "lon": lon}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel that updates the 'radius' Variable of a particle based on the R Field.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def ZonalBC(particle, fieldset, time):
    """
    Kernel to implement zonal periodic boundary conditions.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


###############################################################################
# Custom Particle classes
###############################################################################
class MyParticle(parcels.ScipyParticle):
    """
    Example Particle subclass that includes two custom Variables:
      - radius: updated at each timestep (default 0).
      - radius_start: set once at particle initialization from the R Field.
    """

    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    # We'll initialize radius_start by sampling the R-field at particle creation
    radius_start = parcels.Variable(
        "radius_start",
        dtype=np.float32,
        # For c-grids with no time dimension in R, we can safely sample at time=0
        # If that is not correct for your flow, please adapt as needed.
        initial=lambda p, f: f.R[0, p.depth, p.lat, p.lon],
    )


###############################################################################
# Main script/entrypoint
###############################################################################
def main(args=None):
    # 1) Radial rotation fieldset
    fieldsetRR = radialrotation_fieldset()

    # Create a ParticleSet with our custom MyParticle type
    pset = parcels.ParticleSet(
        fieldset=fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=0
    )

    # Execute the combination of two Kernels:
    #  a) UpdateR
    #  b) AdvectionAnalytical (built-in standard kernel in older versions of Parcels)
    #
    # dt here is set to a large time interval if we want 'analytical' integration in one step.
    # Here we use 9999 days to approximate 'dt = infinity'.
    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=timedelta(days=9999),
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run   {pset.radius[0]}")
    print(f"Change in Particle radius      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre fieldset
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create a meshgrid of initial particle locations
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    # Advection with the 'Analytical' kernel
    psetAA = parcels.ParticleSet(
        fieldset=fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y
    )
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=timedelta(days=9999),
        runtime=timedelta(days=3),
    )

    # Advection with the RK4 kernel
    psetRK4 = parcels.ParticleSet(
        fieldset=fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y
    )
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,  # 0.01 seconds if float; adapt to your desired scale
        runtime=timedelta(days=3),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: AdvectionAnalytical vs. AdvectionRK4")
    plt.show()

    # 3) Bickley Jet fieldset
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add a zonal halo for periodic boundary conditions
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particles for the Analytical approach
    X_bj, Y_bj = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_bj = parcels.ParticleSet(
        fieldset=fieldsetBJ, pclass=parcels.ScipyParticle, lon=X_bj, lat=Y_bj
    )

    psetAA_bj.execute(
        parcels.AdvectionAnalytical + psetAA_bj.Kernel(ZonalBC),
        dt=timedelta(days=9999),
        runtime=timedelta(days=1),
    )

    # Particles for the RK4 approach
    psetRK4_bj = parcels.ParticleSet(
        fieldset=fieldsetBJ, pclass=parcels.JITParticle, lon=X_bj, lat=Y_bj
    )
    psetRK4_bj.execute(
        parcels.AdvectionRK4 + psetRK4_bj.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4_bj.lon, psetRK4_bj.lat, "r.", label="RK4")
    plt.plot(psetAA_bj.lon, psetAA_bj.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: AdvectionAnalytical vs. AdvectionRK4")
    plt.show()


if __name__ == "__main__":
    main()