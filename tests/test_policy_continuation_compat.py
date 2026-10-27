"""Exact runtime receipts must survive an explicitly authorized model boundary."""
import json
import pytest

from apt_agent.context import ContextBuilder
from apt_agent.factory import get_agent
from env.schemas import EpisodeTask
from env.trace import export_checkpoint
from storage import atomic_json, digest
from tests.test_runtime import environment, WaitPolicy


def test_continuation_registry_authorization_is_exact(monkeypatch):
    from env.runtime_compat import contract_upgrade

    env, original = environment()
    original = original.model_copy(update={'resource_hashes': {'tool_registry':'old'}})
    task = original.model_copy(update={
        'run_id':'new-policy', 'source_checkpoint_hash':digest('bundle'),
        'initial_environment_ref':digest('environment'),
        'initial_memory_hash':digest('memory'),
        'initial_visible_until_exclusive':original.interval_ns})
    upgrade = {'task_hash':digest(original.model_dump()),
               'continuation_task_hashes':[digest(task.model_dump())],
               'source_tool_registry':'old', 'target_tool_registry':'new'}
    monkeypatch.setattr('env.runtime_compat.receipt', lambda:{'contract_upgrade':upgrade})
    assert contract_upgrade(original, 'new') == upgrade
    assert contract_upgrade(task, 'new') == upgrade
    assert contract_upgrade(task, 'other') is None
    for change in ({'seed':43}, {'end_ns':task.end_ns+task.interval_ns},
                   {'source_checkpoint_hash':digest('other')},
                   {'budgets':task.budgets.model_copy(update={'max_input_tokens':999999})}):
        assert contract_upgrade(task.model_copy(update=change), 'new') is None
    env.close()


@pytest.mark.parametrize('authorized', [False, True])
def test_cross_policy_warm_start_requires_reviewed_runtime(tmp_path, monkeypatch, authorized):
    from learning.trajectory_generation.generate import continuation

    env, task = environment()
    source = tmp_path/'source'
    agent = get_agent({},env=env,policy=WaitPolicy(),output=source,builder=ContextBuilder(100000))
    agent.reset(task); agent.step(); agent.close()
    atomic_json(source/'run.json', {'production_data':False})
    path = source/'state/checkpoint.json'
    state = json.loads(path.read_text())
    current = state['runner_settings']['implementation_hash']
    state['runner_settings']['implementation_hash'] = digest('previous-runtime')
    atomic_json(path,state)
    bundle_path = tmp_path/'bundle.json'
    export_checkpoint(source,digest(state),bundle_path)
    spec = continuation(bundle_path,'calendar_monitor',run_id='new-policy')
    warm_task = EpisodeTask.model_validate(spec['task'])
    receipt = {'source_runner_hash':state['runner_settings']['implementation_hash'],
               'target_runner_hash':current} if authorized else None
    monkeypatch.setattr('env.runtime_compat.receipt',lambda:receipt)
    fresh,_ = environment()
    policy = WaitPolicy(); policy.policy_hash = 'different-local-policy'
    continued = get_agent({},env=fresh,policy=policy,output=tmp_path/'target',builder=ContextBuilder(50000))
    try:
        if not authorized:
            with pytest.raises(ValueError,match='different runtime contract'):
                continued.reset(warm_task,source_checkpoint=bundle_path)
            return
        continued.reset(warm_task,source_checkpoint=bundle_path)
        assert fresh.decisions == state['environment']['counters']['decisions']
        assert fresh.calls == state['environment']['counters']['calls']
        assert fresh.input_tokens == state['environment']['counters']['input_tokens']
        assert fresh.visible_until == state['visible_until_exclusive']
        assert fresh.task.budgets == task.budgets
        before = dict(state['memory'],run_id=warm_task.run_id,provisional_snapshots=[])
        assert continued.state.memory.snapshot() == before
        assert continued.state.initial_decisions == fresh.decisions
    finally:
        continued.close()
