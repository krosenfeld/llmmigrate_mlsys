
import parcels
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt


def radial_rotation_fieldset(xdim=201, ydim=201):
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]

    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)

    omega = 2 * np.pi / delta(days=1).total_seconds()
    for i in range(xdim):
        for j in range(ydim):
            r = np.sqrt(lon[i]**2 + lat[j]**2)
            phi = np.arctan2(lat[j], lon[i])
            R[j, i] = r
            V[j, i] = -omega * r * np.sin(phi)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def double_gyre_fieldset(times, xdim=51, ydim=51):
    A, delta, omega = 0.25, 0.25, 2 * np.pi
    a, b = 2, 1
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for t, time in enumerate(times):
        sin_omega_t = np.sin(omega * time)
        for i in range(xdim):
            x1 = lon[i] - (lon[1] - lon[0]) / 2
            for j in range(ydim):
                x2 = lat[j] - (lat[1] - lat[0]) / 2
                f = delta * sin_omega_t * x1**2 + (1 - 2 * delta * sin_omega_t) * x1
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = (
                    np.pi
                    * A
                    * np.cos(np.pi * f)
                    * np.sin(np.pi * x2)
                    * (2 * delta * sin_omega_t * x1 + 1 - 2 * delta * sin_omega_t)
                )

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=len(times) == 1
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def bickley_jet_fieldset(times, xdim=51, ydim=51):
    U0, L, r0 = 0.06266, 1770.0, 6371.0
    k1, k2, k3 = 2 / r0, 4 / r0, 6 / r0
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3, c2 = 0.461 * U0, 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    U = np.zeros((len(times), ydim, xdim), dtype=np.float32)
    V = np.zeros((len(times), ydim, xdim), dtype=np.float32)

    for t, time in enumerate(times):
        for i in range(xdim):
            x1 = lon[i] - (lon[1] - lon[0]) / 2
            for j in range(ydim):
                x2 = lat[j] - (lat[1] - lat[0]) / 2
                F1 = eps1 * np.exp(-1j * k1 * c1 * time) * np.exp(1j * k1 * x1)
                F2 = eps2 * np.exp(-1j * k2 * c2 * time) * np.exp(1j * k2 * x1)
                F3 = eps3 * np.exp(-1j * k3 * c3 * time) * np.exp(1j * k3 * x1)
                G = np.real(F1 + F2 + F3)
                G_x = np.real(1j * k1 * F1 + 1j * k2 * F2 + 1j * k3 * F3)
                U[t, j, i] = U0 / (np.cosh(x2 / L) ** 2) + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=len(times) == 1
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


def update_radius(particle, fieldset, time):
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


class MyParticle(parcels.JITParticle):
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)


def zonal_bc(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


def main():
    fieldset_rr = radial_rotation_fieldset()
    pset = parcels.ParticleSet(fieldset_rr, pclass=MyParticle, lon=[0], lat=[4000], time=[0])

    pset.execute(
        pset.Kernel(update_radius) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=delta(hours=24),
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run: {pset.radius[0]}")
    print(f"Change in Particle radius: {pset.radius[0] - pset.radius_start[0]}")

    fieldset_dg = double_gyre_fieldset(times=np.arange(0, 3.1, 0.1))
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))

    pset_aa = parcels.ParticleSet(fieldset_dg, pclass=parcels.JITParticle, lon=X, lat=Y)
    pset_aa.execute(parcels.AdvectionAnalytical, dt=delta(days=1), runtime=delta(days=3))

    pset_rk4 = parcels.ParticleSet(fieldset_dg, pclass=parcels.JITParticle, lon=X, lat=Y)
    pset_rk4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(pset_rk4.lon, pset_rk4.lat, "r.", label="RK4")
    plt.plot(pset_aa.lon, pset_aa.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    fieldset_bj = bickley_jet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)
    fieldset_bj.add_constant("halo_west", fieldset_bj.U.grid.lon[0])
    fieldset_bj.add_constant("halo_east", fieldset_bj.U.grid.lon[-1])
    fieldset_bj.add_periodic_halo(zonal=True)

    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    pset_aa = parcels.ParticleSet(fieldset_bj, pclass=parcels.JITParticle, lon=X, lat=Y, time=0)
    pset_aa.execute(
        parcels.AdvectionAnalytical + pset_aa.Kernel(zonal_bc),
        dt=delta(days=1),
        runtime=delta(days=1),
    )

    pset_rk4 = parcels.ParticleSet(fieldset_bj, pclass=parcels.JITParticle, lon=X, lat=Y)
    pset_rk4.execute(
        parcels.AdvectionRK4 + pset_rk4.Kernel(zonal_bc),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    plt.figure()
    plt.plot(pset_rk4.lon, pset_rk4.lat, "r.", label="RK4")
    plt.plot(pset_aa.lon, pset_aa.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
