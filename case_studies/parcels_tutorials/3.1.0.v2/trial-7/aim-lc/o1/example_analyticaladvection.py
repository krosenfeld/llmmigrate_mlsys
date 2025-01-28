import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import parcels


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a FieldSet representing a radial rotation flow
    on a C-grid for demonstration purposes.
    """
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln ** 2 + lt ** 2), np.arctan2(ln, lt)

    # Rotational frequency for one-day period
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Populate U, V on a C-grid, and compute radius
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            # For V, shift in the x-direction by dx/2
            r_shift, phi_shift = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r_shift * np.sin(phi_shift)
            # For U, shift in the y-direction by dy/2
            r_shift, phi_shift = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r_shift * np.cos(phi_shift)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Create a double gyre FieldSet following
    Froyland and Padberg (2009).
    """
    A = 0.25
    delta_gyre = 0.25
    omega = 2 * np.pi
    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x_shift = lon[i] - dx / 2
            y_shift = lat[j] - dy / 2
            for t in range(len(times)):
                tt = times[t]
                f = (delta_gyre * np.sin(omega * tt) * x_shift**2
                     + (1 - 2 * delta_gyre * np.sin(omega * tt)) * x_shift)
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_shift)
                V[t, j, i] = (np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_shift) *
                              (2 * delta_gyre * np.sin(omega * tt) * x_shift
                               + 1 - 2 * delta_gyre * np.sin(omega * tt)))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    # Allow extrapolation if a single time point
    allow_time_extrapolation = (True if len(times) == 1 else False)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet Field, as in Hadjighasem et al. (2017).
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

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x_shift = lon[i] - dx / 2
            y_shift = lat[j] - dy / 2
            for t in range(len(times)):
                tt = times[t]
                # Complex exponent terms
                f1 = eps1 * np.exp(-1j * k1 * c1 * tt)
                f2 = eps2 * np.exp(-1j * k2 * c2 * tt)
                f3 = eps3 * np.exp(-1j * k3 * c3 * tt)
                F1 = f1 * np.exp(1j * k1 * x_shift)
                F2 = f2 * np.exp(1j * k2 * x_shift)
                F3 = f3 * np.exp(1j * k3 * x_shift)
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)
                # Fill in velocity
                U[t, j, i] = (U0 / np.cosh(y_shift / L) ** 2 +
                              (2 * U0 * np.sinh(y_shift / L) / np.cosh(y_shift / L) ** 3) * G)
                V[t, j, i] = U0 * L * (1.0 / np.cosh(y_shift / L) ** 2) * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = (True if len(times) == 1 else False)
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def UpdateR(particle, fieldset, time):
    """
    Kernel to update the radius property from the R field.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle class that references a pre-built fieldset
    to initialize radius_start from the R field.
    """
    fieldsetRR = radialrotation_fieldset()  # For initial sampling on creation
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)


def ZonalBC(particle, fieldset, time):
    """
    Kernel imposing zonal periodic boundary conditions:
    if a particle exits on the left, re-enter on the right, and vice versa.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main(args=None):
    # 1) Radial rotation example
    fieldsetRR = radialrotation_fieldset()

    # Single particle, checking AdvectionAnalytical
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    pset.execute(
        pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double-gyre example
    timesDG = np.arange(0, 3.1, 0.1)
    fieldsetDG = doublegyre_fieldset(times=timesDG)

    # Place multiple particles for demonstration
    Xdg, Ydg = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetDG_Analytical = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=Xdg, lat=Ydg)

    # Advection with Analytical kernel
    psetDG_Analytical.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Compare to AdvectionRK4
    psetDG_RK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=Xdg, lat=Ydg)
    psetDG_RK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetDG_RK4.lon, psetDG_RK4.lat, "r.", label="RK4")
    plt.plot(psetDG_Analytical.lon, psetDG_Analytical.lat, "b.", label="Analytical")
    plt.title("Double Gyre: RK4 vs Analytical")
    plt.legend()
    plt.show()

    # 3) Bickley Jet example
    timesBJ = np.arange(0, 1.1, 0.1) * 86400
    fieldsetBJ = bickleyjet_fieldset(times=timesBJ)

    # Add constants for zonal periodic domain
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Now place some test particles
    Xbj, Ybj = np.meshgrid(
        np.arange(0, 19900, 100),  # horizontally
        np.arange(-100, 100, 100)  # vertically (small range here as example)
    )
    psetBJ_Analytical = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xbj, lat=Ybj, time=0)

    # Advection with Analytical + periodic BC kernel
    psetBJ_Analytical.execute(
        parcels.AdvectionAnalytical + psetBJ_Analytical.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # Compare with RK4
    psetBJ_RK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xbj, lat=Ybj)
    psetBJ_RK4.execute(
        parcels.AdvectionRK4 + psetBJ_RK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    plt.figure()
    plt.plot(psetBJ_RK4.lon, psetBJ_RK4.lat, "r.", label="RK4")
    plt.plot(psetBJ_Analytical.lon, psetBJ_Analytical.lat, "b.", label="Analytical")
    plt.title("Bickley Jet: RK4 vs Analytical (with Periodic BC)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()