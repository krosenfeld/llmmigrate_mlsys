import sciris as sc

def test_cpu_performance():
    t_bls = [sc.toc(sc.tic(), output=True) for _ in range(50)]
    return min(t_bls)
