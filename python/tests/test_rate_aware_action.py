import numpy as np
import pytest

from action_mapping import (ABSOLUTE_EXECUTION, BRIDGE_NAMES, INCREMENTAL_EXECUTION,
                            NP_EXECUTION, WEIGHT_EXECUTION, action_contract,
                            check_model_contract, execute_rate_action)


def contract(mode):
    result = {'rl.action_execution_mode':mode, 'rl.min_np':(20.,), 'rl.max_np':(24.,),
              'rl.np_step':(1.,), 'rl.max_np_change_per_decision':(2.,),
              'rl.max_weight_ratio_per_decision':(1.30,), 'mpc.np':(22.,)}
    for name in BRIDGE_NAMES[1:]:
        result[f'rl.{name}_values']=(80.,100.,120.)
        result[f'weights.{name}']=(100.,)
    return result


def test_zero_holds_and_clipping_preserves_request():
    prior = [24.,120.,80.,105.]
    request, applied, *_ = execute_rate_action([0.]*4,prior,contract(INCREMENTAL_EXECUTION))
    np.testing.assert_array_equal(request,prior)
    np.testing.assert_array_equal(applied,prior)
    request, applied, low, high = execute_rate_action([1.,1.,-1.,1.],prior,contract(INCREMENTAL_EXECUTION))
    np.testing.assert_allclose(request,[26.,129.6,80./1.08,113.4],rtol=1e-12)
    np.testing.assert_allclose(applied,np.clip(request,low,high),rtol=1e-12)
    assert np.all((applied[1:]/prior[1:]) <= 1.08+1e-12)
    assert np.all((np.asarray(prior)[1:]/applied[1:]) <= 1.08+1e-12)


@pytest.mark.parametrize(('action','step','expected'),[
    (.25,1,23),(-.25,1,21),(.49,2,22),(-.50,2,20),(.75,1,24),
    (np.nextafter(.25,0.),1,22),(np.nextafter(-.25,0.),1,22),
])
def test_np_rounds_ties_away_and_respects_grid(action,step,expected):
    validated=contract(INCREMENTAL_EXECUTION)
    validated['rl.np_step']=(step,)
    _,applied,*_=execute_rate_action([action,0,0,0],[22,100,100,100],validated)
    assert applied[0]==expected


def test_hybrid_modes_preserve_other_axes():
    state, action = [24,110,95,90],[0,.7,-.4,.4]
    results={mode:execute_rate_action(action,state,contract(mode))[1]
             for mode in (ABSOLUTE_EXECUTION,NP_EXECUTION,WEIGHT_EXECUTION,INCREMENTAL_EXECUTION)}
    np.testing.assert_array_equal(results[NP_EXECUTION][1:],results[ABSOLUTE_EXECUTION][1:])
    np.testing.assert_array_equal(results[WEIGHT_EXECUTION][1:],results[INCREMENTAL_EXECUTION][1:])
    assert results[NP_EXECUTION][0]==results[INCREMENTAL_EXECUTION][0]==24
    assert results[WEIGHT_EXECUTION][0]==results[ABSOLUTE_EXECUTION][0]==22


def test_legacy_and_incremental_models_cannot_be_mixed(tmp_path):
    existing=tmp_path/'old.ini'
    existing.write_text('[rl]\npolicy_action_dims=4\npolicy_action_names=np,q_y,q_psi,r_delta\n',encoding='utf-8')
    new=tmp_path/'new.ini'
    new.write_text(f'[inherit]\nbase=old.ini\n[rl]\naction_execution_mode={INCREMENTAL_EXECUTION}\n',encoding='utf-8')
    assert action_contract(existing)==(BRIDGE_NAMES,'named_actions_v1')
    assert action_contract(new)==(BRIDGE_NAMES,INCREMENTAL_EXECUTION)
    (tmp_path/'manifest.json').write_text('{"action_mapping_version":"named_actions_v1"}',encoding='utf-8')
    with pytest.raises(ValueError,match='mapping version'):
        check_model_contract(tmp_path/'final_model.zip',new)
    (tmp_path/'manifest.json').write_text(f'{{"action_mapping_version":"{INCREMENTAL_EXECUTION}"}}',encoding='utf-8')
    with pytest.raises(ValueError,match='mapping version'):
        check_model_contract(tmp_path/'final_model.zip',existing)
