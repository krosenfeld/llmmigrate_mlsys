
# ... (rest of the code remains the same)

def SampleVel_correct(particle, fieldset, time):
    try:
        u, v = fieldset.UV[particle]
    except RuntimeError as e:
        if 'Extrapolation failed' in str(e):
            raise ExtrapolationError('Extrapolation failed')
        else:
            raise

pset = ParticleSet(fieldset=fieldset, pclass=JITParticle, lon=lon, lat=lat, time=time)
pset.execute(SampleVel_correct)

# ... (rest of the code remains the same)
