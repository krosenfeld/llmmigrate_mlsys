
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta as delta
import parcels


##############################################################################
# Fieldset creation functions
##############################################################################


def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Create a 2D FieldSet for radial rotation (on a 'flat' mesh),
    placed on a C-grid so that U and V are offset in space.
    """
    # Domain size (x in [-a/2, a/2], y in [-b/2, b/2])
    a = b = 20000.0
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)

    # Grid spacing
    dx = lon[2] - lon[1]
    dy = lat[2] - lat[1]

    # Prepare arrays
    U = np.zeros((ydim, xdim), dtype=np.float32)
    V = np.zeros((ydim, xdim), dtype=np.float32)
    R = np.zeros((ydim, xdim), dtype=np.float32)  # radius field

    def calc_r_phi(lon_val, lat_val):
        r = np.sqrt(lon_val**2 + lat_val**2)
        phi = np.arctan2(lon_val, lat_val)  # note the argument order
        return r, phi

    # Angular velocity: 1 rotation per day
    omega = 2 * np.pi / delta(days=1).total_seconds()

    # Fill in velocity fields and radius
    for i in range(xdim):
        for j in range(ydim):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r

            # For V, shift the x-grid by dx/2
            rV, phiV = calc_r_phi(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * rV * np.sin(phiV)

            # For U, shift the y-grid by dy/2
            rU, phiU = calc_r_phi(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * rU * np.cos(phiU)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    # Optionally set interpolation method for a conceptual "C-grid"
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"

    return fieldset


def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double Gyre FieldSet (on a C-grid).
    Implemented following standard references for double-gyre parameters.
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    # Domain size
    a, b = 2, 1
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)

    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)

    for i in range(xdim):
        for j in range(ydim):
            xC = lon[i] - dx / 2  # center for V
            yC = lat[j] - dy / 2  # center for U
            for t in range(len(times)):
                time = times[t]
                f = (delta * np.sin(omega * time) * xC**2
                     + (1 - 2*delta*np.sin(omega*time)) * xC)
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * yC)
                V[t, j, i] = (np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * yC)
                              * (2*delta*np.sin(omega*time)*xC + 1
                                 - 2*delta*np.sin(omega*time)))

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
    Bickley Jet Field (on a C-grid).
    Following typical Bickley Jet parameters from the literature.
    """
    # Constants from references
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

    # Domain: in x ~ [0, π*r0], y ~ [-3500, 3500]
    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b/2, b/2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    V = np.zeros((times.size, ydim, xdim), dtype=np.float32)
    P = np.zeros((times.size, ydim, xdim), dtype=np.float32)  # If needed

    for i in range(xdim):
        for j in range(ydim):
            xC = lon[i] - dx / 2
            yC = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]

                # Complex exponent factors
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * xC)
                F2 = f2 * np.exp(1j * k2 * xC)
                F3 = f3 * np.exp(1j * k3 * xC)

                # Summations for real parts
                G = np.real(F1 + F2 + F3)
                Gx = np.real(1j*k1*F1 + 1j*k2*F2 + 1j*k3*F3)

                # Velocity expressions
                U[t, j, i] = (U0 / (np.cosh(yC / L)**2)
                              + 2*U0*np.sinh(yC/L)/(np.cosh(yC/L)**3)*G)
                V[t, j, i] = U0 * L * (1.0/np.cosh(yC/L))**2 * Gx

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}

    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


##############################################################################
# Particle and kernel definitions
##############################################################################


class MyParticle(parcels.ScipyParticle):
    """
    Example custom Particle class storing two custom variables:

    radius -> updated by the kernel UpdateR
    radius_start -> set once, at the start
    """
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)


def InitializeRadius(particle, fieldset, time):
    """
    Kernel to initialize the particle's radius_start from the field R.
    """
    particle.radius_start = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def UpdateR(particle, fieldset, time):
    """
    Kernel to update the 'radius' variable from the R field at every
    time step or sub-step.
    """
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


def ZonalBC(particle, fieldset, time):
    """
    Simple boundary condition that enforces zonal periodicity.
    """
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


##############################################################################
# Main demonstration function
##############################################################################


def main(args=None):
    # 1) Radial rotation demonstration
    fieldsetRR = radialrotation_fieldset()
    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4000, time=0)

    # Initialize radius_start, then run with AdvectionAnalytical
    pset.execute(
        pset.Kernel(InitializeRadius) + pset.Kernel(UpdateR) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run: {pset.radius_start[0]}")
    print(f"Particle radius at end of run:   {pset.radius[0]}")
    print(f"Change in Particle radius:      {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre demonstration
    # Generate fieldset over t in [0, 3]
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Place a grid of particles
    Xg, Yg = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=Xg, lat=Yg)

    # Analytical advection
    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # Compare with RK4 advection
    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=Xg, lat=Yg)
    psetRK4.execute(
        parcels.AdvectionRK4,
        dt=0.01,
        runtime=3,
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre: final particle positions")
    plt.show()

    # 3) Bickley Jet demonstration
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    # Add constants for periodic bounding
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particle grid in Bickley Jet
    Xb, Yb = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))
    psetAA_BJ = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=Xb, lat=Yb, time=0)

    psetAA_BJ.execute(
        parcels.AdvectionAnalytical + psetAA_BJ.Kernel(ZonalBC),
        dt=np.inf,
        runtime=delta(days=1),
    )

    psetRK4_BJ = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=Xb, lat=Yb)
    psetRK4_BJ.execute(
        parcels.AdvectionRK4 + psetRK4_BJ.Kernel(ZonalBC),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4_BJ.lon, psetRK4_BJ.lat, "r.", label="RK4")
    plt.plot(psetAA_BJ.lon, psetAA_BJ.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet: final particle positions")
    plt.show()


# Standard entrypoint
if __name__ == "__main__":
    main()