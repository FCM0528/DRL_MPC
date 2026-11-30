"""Selection/contract tests only. Physical validation requires genuine Browser exports."""
import pytest

from development_validation import PRIMARY, nearest_anchor, selection_score, verify_adaptation


def test_anchor_has_frozen_speed_and_grip_tie_breakers():
    cases = dict(a=dict(speed_kmh=60.,road_mu=.8),b=dict(speed_kmh=65.,road_mu=.8),
                 c=dict(speed_kmh=70.,road_mu=.8),d=dict(speed_kmh=70.,road_mu=.6))
    assert nearest_anchor(cases,62.5,.8)=='b'
    assert nearest_anchor(cases,70.,.7)=='d'


def test_development_score_puts_worst_wave_and_safety_first():
    cases = {key: dict(baselines={'neutral': {'metrics': dict.fromkeys(PRIMARY,1.)}}) for key in ('a','b','c')}
    rows = [dict(physical_signature=key,legal=True,rmse_heading_deg=.5,steering_rate_rms_degps=2.,
                 **dict.fromkeys(PRIMARY,.5)) for key in cases]
    improved_mean = [dict(row,mae_y_m=.1) for row in rows]
    improved_mean[2]['peak2'] = .6
    assert selection_score(rows,cases) < selection_score(improved_mean,cases)
    assert selection_score([dict(rows[0],legal=False),*rows[1:]],cases) is None
    with pytest.raises(ValueError,match='every case'):
        selection_score(rows[:2],cases)


def test_development_permits_only_native_reward_reference_changes(tmp_path):
    base = tmp_path/'source.ini'
    base.write_text('[rl]\nmax_weight_ratio_per_decision=1.30\n'
                    '[rl_reward]\nmode=joint_tracking_wave_balance_v2\n',encoding='utf-8')
    derived = tmp_path/'development.ini'
    derived.write_text('[inherit]\nbase=source.ini\n[rl_reward]\n'
                       'wave_peak_1_m=.1\nwave_peak_2_m=.2\nwave_rmse_1_m=.05\nwave_rmse_2_m=.07\n',
                       encoding='utf-8')
    case = dict(baselines={'neutral': {'metrics': dict(peak1=.1,peak2=.2,rmse1=.05,rmse2=.07)}})
    verify_adaptation(base,derived,case)
    derived.write_text(derived.read_text(encoding='utf-8')+'[rl]\nmax_weight_ratio_per_decision=1.08\n',encoding='utf-8')
    with pytest.raises(ValueError,match='exact observation'):
        verify_adaptation(base,derived,case)
