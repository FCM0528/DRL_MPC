"""Explicit policy coordinates; the C++ wire protocol always has four coordinates."""
from pathlib import Path
import json
import math
import numpy as np
from scenario import resolve_config_value, controller_policy_signature

BRIDGE_NAMES = ('np', 'q_y', 'q_psi', 'r_delta')
SUPPORTED = {('q_y',), ('q_y','q_psi'), ('q_y','q_psi','r_delta'), BRIDGE_NAMES[:2], BRIDGE_NAMES[:3], BRIDGE_NAMES}
ABSOLUTE_EXECUTION = 'absolute_log_slew_v2'
INCREMENTAL_EXECUTION = 'incremental_log_rate_v1'
NP_EXECUTION = 'incremental_np_rate_v1'
WEIGHT_EXECUTION = 'incremental_weights_rate_v1'
INCREMENTAL_MODES = {INCREMENTAL_EXECUTION, NP_EXECUTION, WEIGHT_EXECUTION}


def action_contract(config):
    raw = resolve_config_value(config, 'rl', 'policy_action_names', '')
    dims = int(resolve_config_value(config, 'rl', 'policy_action_dims', '4'))
    if raw.strip():
        names = tuple(v.strip().strip('\"\'').lower() for v in raw.strip().strip('[]').split(','))
        if names not in SUPPORTED or len(names) != dims:
            raise ValueError('Unsupported policy_action_names or dimension mismatch')
        mode = resolve_config_value(config, 'rl', 'action_execution_mode', ABSOLUTE_EXECUTION).lower()
        if mode in INCREMENTAL_MODES and names == BRIDGE_NAMES:
            return names, mode
        if mode != ABSOLUTE_EXECUTION:
            raise ValueError('Unsupported execution mode or missing four named actions')
        return names, 'named_actions_v1'
    if resolve_config_value(config, 'rl', 'action_execution_mode', ABSOLUTE_EXECUTION).lower() != ABSOLUTE_EXECUTION:
        raise ValueError('Incremental execution requires four named actions')
    if dims not in (2,3,4):
        raise ValueError('Legacy policy_action_dims must be 2, 3 or 4')
    return BRIDGE_NAMES[:dims], 'legacy_prefix_v1'


def bridge_action(action, names):
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (len(names),) or not np.all(np.isfinite(values)) or np.any(np.abs(values)>1):
        raise ValueError('Policy action has invalid shape, finite values or bounds')
    result = np.zeros(4, dtype=np.float64)
    for i, name in enumerate(names): result[BRIDGE_NAMES.index(name)] = values[i]
    return result


def rate_action_center(contract):
    return np.array([contract['mpc.np'][0], *(contract[f'weights.{key}'][0] for key in BRIDGE_NAMES[1:])])


def _rounded_nearest(value):
    magnitude = abs(value)
    integer = math.floor(magnitude)
    return int(math.copysign(integer+(magnitude-integer>=.5),value))


def execute_rate_action(actor, prior, contract):
    """Independent Python reference for the full and partial incremental C++ modes."""
    action = bridge_action(actor, BRIDGE_NAMES)
    previous = np.asarray(prior, dtype=np.float64)
    mode = contract.get('rl.action_execution_mode', ABSOLUTE_EXECUTION)
    if mode != ABSOLUTE_EXECUTION and mode not in INCREMENTAL_MODES:
        raise ValueError('Unknown action execution mode')
    low = np.array([contract['rl.min_np'][0], *(contract[f'rl.{key}_values'][0] for key in BRIDGE_NAMES[1:])])
    high = np.array([contract['rl.max_np'][0], *(contract[f'rl.{key}_values'][-1] for key in BRIDGE_NAMES[1:])])
    center = rate_action_center(contract)
    limit, step = (int(contract[f'rl.{key}'][0]) for key in ('max_np_change_per_decision', 'np_step'))
    if previous.shape != (4,) or not np.isfinite(previous).all() or np.any(previous <= 0):
        raise ValueError('Expected four finite positive executed parameters')
    if mode in (NP_EXECUTION, INCREMENTAL_EXECUTION):
        delta = action[0]*limit/step
        np_request = previous[0] + _rounded_nearest(delta)*step
        np_executed = float(np.clip(np_request, low[0], high[0]))
    else:
        absolute = center[0]+action[0]*(high[0]-center[0] if action[0]>=0 else center[0]-low[0])
        np_request = low[0]+_rounded_nearest((absolute-low[0])/step)*step
        np_executed = float(np.clip(np_request, previous[0]-limit, previous[0]+limit))
    if mode in (WEIGHT_EXECUTION, INCREMENTAL_EXECUTION):
        weights_requested = previous[1:]*np.exp(action[1:]*math.log(1.08))
        weights_executed = np.clip(weights_requested, low[1:], high[1:])
    else:
        anchor = np.log(center[1:])
        targets = anchor+action[1:]*np.where(action[1:]>=0, np.log(high[1:]/center[1:]), np.log(center[1:]/low[1:]))
        step_log = math.log(contract['rl.max_weight_ratio_per_decision'][0])
        weights_requested = np.exp(targets)
        weights_executed = np.exp(np.clip(targets, np.log(previous[1:])-step_log, np.log(previous[1:])+step_log))
    return np.r_[np_request, weights_requested], np.r_[np_executed, weights_executed], low, high


def rate_action_audit(data, contract):
    """Check held MPC samples and return a decision-resolution parameter ledger."""
    stride = int(contract['rl.decision_steps'][0])
    initial = rate_action_center(contract)
    executed = np.column_stack([data[key] for key in BRIDGE_NAMES])
    actor = np.column_stack([data[f'action_{key}_normalized'] for key in BRIDGE_NAMES])
    requested = np.column_stack([data[f'target_{key}'] for key in BRIDGE_NAMES])
    if not len(executed) or not np.isfinite([executed, actor, requested]).all():
        raise ValueError('Empty or nonfinite MPC action trace')
    indices = np.arange(len(executed))//stride
    for signal in (executed, actor, requested):
        np.testing.assert_array_equal(signal, signal[::stride][indices])
    before = np.vstack([initial, executed[::stride][:-1]])
    expected = [execute_rate_action(a, p, contract) for a,p in zip(actor[::stride], before, strict=True)]
    accepted = executed[::stride]
    target = requested[::stride]
    np.testing.assert_allclose(target, [r[0] for r in expected], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(accepted, [r[1] for r in expected], rtol=1e-12, atol=1e-11)
    low, high = expected[0][2:]
    return before, actor[::stride], target, accepted, low, high


def check_model_contract(model_path, config, *, simfile=None):
    names, version = action_contract(config)
    path=Path(model_path).resolve()
    source=next((p/'manifest.json' for p in path.parents if (p/'manifest.json').is_file()),None)
    if source is None:
        if version=='named_actions_v1' or version in INCREMENTAL_MODES:
            raise ValueError('Named action policy requires provenance manifest')
        return
    manifest=json.loads(source.read_text(encoding='utf-8'))
    prior=tuple(manifest.get('policy_action_names',BRIDGE_NAMES[:int(manifest.get('policy_action_dims',4))]))
    prior_version=manifest.get('action_mapping_version','legacy_prefix_v1')
    if prior_version=='case_conditioned_named_actions_v1' or (
            prior_version in INCREMENTAL_MODES and 'case_contracts' in manifest):
        from scenario_sets import describe_case
        from train import controller_config_hashes

        expected = 'named_actions_v1' if prior_version=='case_conditioned_named_actions_v1' else prior_version
        if simfile is None or prior!=names or version!=expected:
            raise ValueError('Conditioned policy requires an explicit frozen physical case and four named actions')
        signature=describe_case(simfile)['experiment_signature']
        case=manifest['case_contracts'].get(signature)
        if case is None or controller_config_hashes(Path(config))!=case['config_chain_sha256']:
            raise ValueError('Conditioned policy config is not the frozen contract for this physical case')
        return
    if prior!=names or prior_version!=version:
        raise ValueError('Model action names/mapping version differ from evaluation config')
    frozen=manifest.get('frozen_config')
    if frozen and Path(frozen).is_file():
        if controller_policy_signature(frozen)!=controller_policy_signature(config):
            raise ValueError('Model controller/reward/observation contract differs from evaluation config (including track_course)')
    elif version=='named_actions_v1' or version in INCREMENTAL_MODES:
        raise ValueError('Named policy requires its frozen controller configuration')


def inverse_qy(weight,center=18400.,low=11500.,high=23920.):
    if not low-1e-8<=weight<=high+1e-8:raise ValueError('Requested Qy outside unchanged action range')
    weight=float(np.clip(weight,low,high))
    if weight==low:return -1.
    if weight==high:return 1.
    return np.log(weight/center)/(np.log(high/center) if weight>=center else np.log(center/low))
