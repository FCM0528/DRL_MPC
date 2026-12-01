"""Units and bypass contracts. Native CarSim parity is checked by the experiment."""
import numpy as np

from condition_aware_tqc import condition_gate, policy_step, residual_action


def test_physical_gate_and_midpoints():
    cases=((60,.8,0),(65,.8,0),(70,.8,0),(70,.6,1),(75,.8,.5),(80,.8,1),
           (62.5,.8,0),(77.5,.8,.75),(70,.7,.5))
    np.testing.assert_allclose([condition_gate(v,m) for v,m,_ in cases],[g for _,_,g in cases],
                               atol=1e-15,rtol=0)


def test_zero_gate_never_executes_residual_model():
    class Frozen:
        def action(self, observation):
            return [-.33,.22,-.89,.96]

    class Residual:
        def predict(self, *args, **kwargs):
            raise AssertionError('Protected case evaluated the residual model')

    row=policy_step(Frozen(),Residual(),np.zeros(20),0)
    np.testing.assert_array_equal(row['final'],row['base'])
    np.testing.assert_array_equal(row['effective'],np.zeros(4))


def test_residual_limit_and_clip_preserve_learning_coordinates():
    out=residual_action([1,-1,0,.95],[1,-1,-1,1],.5)
    np.testing.assert_array_equal(out['unit'],[1,-1,-1,1])
    np.testing.assert_array_equal(out['delta'],[.25,-.25,-.25,.25])
    np.testing.assert_array_equal(out['final'],[1,-1,-.125,1])
    np.testing.assert_array_equal(out['clipped'],[True,True,False,True])
