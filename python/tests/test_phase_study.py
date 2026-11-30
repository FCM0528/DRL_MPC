import numpy as np
from gymnasium import spaces

from balanced_replay import CaseBalancedReplayBuffer
from phase_reward import constraint_potential, cumulative_wave_errors, phase_reward_terms
from phase_study import calibrated_range


def test_calibrated_range_includes_references_and_preserves_weak():
    assert calibrated_range([2000,8000,18000])==[1600,2000,22500]
    assert calibrated_range([18000,8000,2000])==[1600,18000,22500]


def test_phase_loss_counts_a_running_peak_only_once_and_is_credit_discounted():
    data=dict(x_m=np.array([1.,2.,3.,4.]),previous_x_m=np.array([0.,1.,2.,3.]),
              ey_m=np.array([.5,.5,.5,.8]),body_ay_mps2=np.zeros(4),
              measured_beta_rad=np.zeros(4),sideslip_rad=np.zeros(4))
    got=phase_reward_terms(data,(0.,2.,4.),[[1.,1.]]*3,2,.98)
    np.testing.assert_allclose(got['wave_peak']*.98**np.array([0,0,1,1]),[7.,3.,0.,4.2])
    assert np.all(got['wave_tracking']>=0)
    assert not np.any(got['safety_addition'])


def test_balanced_replay_preserves_native_case_and_samples_equally():
    ids=tuple(f'case_{i}' for i in range(6))
    buf=CaseBalancedReplayBuffer(64,spaces.Box(-1.,1.,shape=(2,)),spaces.Box(-1.,1.,shape=(4,)),
                                 scenario_ids=ids,seed=42,device='cpu')
    for idx,case in enumerate(ids):
        for _ in range(idx+1):
            buf.add(np.zeros((1,2)),np.zeros((1,2)),np.full((1,4),idx/6),np.zeros(1),np.zeros(1),
                    [{'scenario_id':case,'segment':idx%3}])
    buf.sample(256)
    audit=buf.sampling_audit()
    assert sorted(audit['draws'].values())==[42,42,43,43,43,43]
    assert audit['transitions_by_segment']['case_4']==[0,5,0]
    np.testing.assert_allclose(buf.actions[-1+buf.size(),0],np.full(4,5/6))


def test_v4_excess_cost_is_causal_and_charged_per_wave():
    data=dict(x_m=np.array([1.,2.,3.,4.]),previous_x_m=np.arange(4.),
              ey_m=np.array([.5,.5,2.,2.]),body_ay_mps2=np.zeros(4),
              measured_beta_rad=np.zeros(4),sideslip_rad=np.zeros(4))
    prior=phase_reward_terms(data,(0.,2.,4.),[[1.,1.]]*3,2,.98)
    got=phase_reward_terms(data,(0.,2.,4.),[[1.,1.]]*3,2,.98,(.25,.30,.10))
    for key in prior:
        np.testing.assert_array_equal(prior[key],got[key])
    np.testing.assert_array_equal(got['wave_constraint'][:2],np.zeros(2))
    np.testing.assert_allclose(got['wave_constraint'].sum()*.98/40.,.65)
    prefix={key:values[:3] for key,values in data.items()}
    np.testing.assert_array_equal(
        phase_reward_terms(prefix,(0.,2.,4.),[[1.,1.]]*3,2,.98,(.25,.30,.10))['wave_constraint'],
        got['wave_constraint'][:3])


def test_v4_neutral_sits_on_constraint_boundary_on_a_nonuniform_grid():
    data=dict(x_m=np.array([.1,.7,1.,1.7,2.]),previous_x_m=np.array([0.,.1,.7,1.,1.7]),
              ey_m=np.array([.25,2.,1.,.5,2.]))
    linear,square,peaks=cumulative_wave_errors(data,(0.,1.,2.),[[1.,1.],[1.,1.],[2.,2.]])
    factors=(linear.sum(axis=0),np.sqrt(square.sum(axis=0)))
    np.testing.assert_allclose(constraint_potential(linear,square,peaks,(.25,.3,.1),factors),0.,atol=1e-15)
    assert np.any(constraint_potential(linear,square,peaks,(.25,.3,.1),((1.,1.),(1.,1.)))>0)


def test_replay_audit_resolves_a_float32_rounding_boundary(tmp_path):
    import pickle
    import pytest
    from stable_baselines3.common.buffers import ReplayBuffer
    from dataset_manager import sha
    from multi_case import verify_replay_rewards

    space=spaces.Box(-1.,1.,shape=(1,))
    buffer=ReplayBuffer(2,space,space,device='cpu')
    sample=np.zeros((1,1),dtype=np.float32)
    precise=1.00063500000001
    buffer.add(sample,sample,sample,np.array([-precise]),np.array([1]),[{}])
    archive=tmp_path/'replay_buffer.pkl'
    with archive.open('wb') as f:
        pickle.dump(buffer,f)
    episode=tmp_path/'solver_train'/'episode_000001'
    episode.mkdir(parents=True)
    (tmp_path/'episode_returns.csv').write_text('episode,decisions\n1,1\n')
    (episode/'bridge_trace.csv').write_text(f'x_m,reward_total_loss\n1,{precise}\n')
    ledger=episode/'decision_reward.csv'
    fields='steps,failed,qp_penalty,terminal_penalty,decision_reward\n'
    ledger.write_text(fields+'1,0,0,0,-1.00064\n')
    manifest=dict(training_data=dict(replay_buffer_sha256=sha(archive),collected_decisions=1))
    assert verify_replay_rewards(tmp_path,manifest)['verified_from_full_precision_steps']==1
    ledger.write_text(fields+'1,0,0,0,-1.00069\n')
    with pytest.raises(ValueError,match='full-precision'):
        verify_replay_rewards(tmp_path,manifest)
