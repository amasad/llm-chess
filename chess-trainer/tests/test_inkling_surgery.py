import numpy as np
from chess_trainer.inkling_surgery import component


def test_projection_and_random_match():
    rng=np.random.default_rng(83)
    a=rng.normal(size=(4,32));b=rng.normal(size=(20,4))
    before=np.linalg.svd(b@a,compute_uv=False)
    proj,n,share=component(a,b,rng,False)
    random,_,_=component(a,b,rng,True)
    assert np.isclose(n,before[0])
    assert np.isclose(np.linalg.norm((b-random)@a),n)
    assert np.isclose(np.linalg.norm((b-proj)@a),n)
    assert np.isclose(np.linalg.norm(proj@a)**2,(1-share)*np.linalg.norm(b@a)**2)
    np.testing.assert_allclose(np.linalg.svd(proj@a,compute_uv=False)[:3],before[1:4],rtol=1e-5)
