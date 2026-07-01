from __future__ import annotations

import json, math, os, re, time, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from qa_pipeline.core.paths import QA_CACHE_DIR, REPORTS_DIR
from qa_pipeline.core.runtime_logger import log_event
from qa_pipeline.core.vdi_agent_control import list_agents, create_agent_job
from qa_pipeline.core.central_workspace import resolve_worker_framework_root, with_unique_artifact_env, wrap_command_for_worker_path

SPEC_SUFFIXES = ('.spec.ts','.specs.ts','.test.ts','.spec.js','.specs.js','.test.js','.spec.mjs','.specs.mjs','.test.mjs','.spec.cjs','.specs.cjs','.test.cjs','.feature')
HISTORY_ROOT = QA_CACHE_DIR / 'framework-execution-history'
CENTRAL_REPORT_DIR = REPORTS_DIR / 'existing-framework'
ACTIVE_RUNS = QA_CACHE_DIR / 'distributed-runs'
MASTER_AGENT_ID = '__MASTER_VM__'


def _now() -> str:
    return datetime.now().isoformat(timespec='seconds')


def _now_id() -> str:
    return datetime.now().strftime('%Y%m%d-%H%M%S')


def _hash_path(path: str) -> str:
    return hashlib.sha1(str(path).lower().encode('utf-8', errors='ignore')).hexdigest()[:12]


def _safe_read(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8', errors='replace'))
    except Exception:
        pass
    return default


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _framework_history_dir(framework_path: str) -> Path:
    return HISTORY_ROOT / _hash_path(framework_path or 'unknown')


def _framework_local_history_dir(framework_path: str) -> Path:
    return Path(framework_path).expanduser().resolve() / '.aiqa-history'


def _framework_local_reports_dir(framework_path: str) -> Path:
    return _framework_local_history_dir(framework_path) / 'reports'


def _framework_run_dir(framework_path: str, run_id: str) -> Path:
    return _framework_local_history_dir(framework_path) / 'distributed-runs' / run_id


def _central_run_dir(framework_path: str, run_id: str) -> Path:
    return ACTIVE_RUNS / _hash_path(framework_path or 'unknown') / run_id


def get_framework_distributed_report_path(framework_path: str) -> Path:
    return _framework_local_reports_dir(framework_path) / 'distributed-execution-report.html'


def get_framework_history_report_path(framework_path: str) -> Path:
    return _framework_local_reports_dir(framework_path) / 'framework-execution-history.html'


def append_execution_history(framework_path: str, payload: dict[str, Any], mirror_to_framework: bool = True) -> dict[str, Any]:
    ts = _now()
    record = {**(payload or {}), 'history_recorded_at': ts, 'framework_path': str(framework_path or payload.get('framework_path') or '')}
    key = _hash_path(record['framework_path'])
    central = _framework_history_dir(record['framework_path'])
    central.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + '\n'
    with (central / 'executions.jsonl').open('a', encoding='utf-8') as fh:
        fh.write(line)
    _write(central / 'latest-execution.json', record)
    mirrored = False
    local_path = None
    if mirror_to_framework and record['framework_path']:
        try:
            local = _framework_local_history_dir(record['framework_path'])
            local.mkdir(parents=True, exist_ok=True)
            with (local / 'executions.jsonl').open('a', encoding='utf-8') as fh:
                fh.write(line)
            _write(local / 'latest-execution.json', record)
            local_path = str(local / 'executions.jsonl')
            mirrored = True
        except Exception as exc:
            record['framework_history_warning'] = f'{type(exc).__name__}: {exc}'
    log_event('framework_history', 'Execution/RCA history saved for framework.', status='ok', progress=100, details={'framework_key': key, 'mirrored': mirrored})
    return {'ok': True, 'framework_key': key, 'central_history': str(central / 'executions.jsonl'), 'framework_history': local_path, 'mirrored_to_framework': mirrored, 'record': record}


def list_framework_history(framework_path: str = '', limit: int = 50) -> dict[str, Any]:
    dirs = []
    if framework_path:
        dirs.append(_framework_history_dir(framework_path))
        dirs.append(_framework_local_history_dir(framework_path))
    else:
        dirs.extend([p for p in HISTORY_ROOT.glob('*') if p.is_dir()])
    records: list[dict[str, Any]] = []
    for d in dirs:
        f = d / 'executions.jsonl'
        if not f.exists():
            continue
        for line in f.read_text(encoding='utf-8', errors='replace').splitlines()[-limit:]:
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    records = sorted(records, key=lambda r: str(r.get('history_recorded_at') or r.get('generated_at') or ''), reverse=True)[:limit]
    html = write_history_report(records, framework_path)
    return {'ok': True, 'framework_path': framework_path, 'records': records, 'count': len(records), 'html_report': str(html), 'html_report_url': '/artifacts/reports/existing-framework/framework-execution-history.html', 'message': f'Loaded {len(records)} history record(s).'}


def write_history_report(records: list[dict[str, Any]], framework_path: str = '') -> Path:
    CENTRAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        stage = r.get('stage') or r.get('type') or r.get('action') or 'execution'
        status = r.get('status') or ('passed' if r.get('ok') else 'warning')
        selected = r.get('selected_tests') or r.get('failed_specs') or r.get('shards') or []
        if isinstance(selected, list):
            selected = '<br/>'.join(str(x) for x in selected[:12])
        rows.append(f"<tr><td>{r.get('history_recorded_at') or r.get('generated_at') or ''}</td><td>{stage}</td><td>{status}</td><td>{r.get('framework_path') or framework_path}</td><td>{selected}</td><td><pre>{json.dumps(r, indent=2, ensure_ascii=False)[:2500]}</pre></td></tr>")
    html = CENTRAL_REPORT_DIR / 'framework-execution-history.html'
    html.write_text(f"""<!doctype html><html><head><meta charset='utf-8'/><title>Framework Execution History</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;background:#f8fafc;color:#0f172a;margin:24px}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{border:1px solid #cbd5e1;padding:8px;vertical-align:top}}th{{background:#1e293b;color:white}}pre{{white-space:pre-wrap;max-height:220px;overflow:auto;background:#0f172a;color:#d1fae5;padding:8px;border-radius:6px}}</style></head><body>
<h1>Framework Execution History</h1><p>This report combines execution, RCA, self-healing, human approval and distributed-run memory for the selected framework.</p><table><thead><tr><th>Time</th><th>Stage</th><th>Status</th><th>Framework</th><th>Scope</th><th>Details</th></tr></thead><tbody>{''.join(rows) or '<tr><td colspan="6">No history found.</td></tr>'}</tbody></table></body></html>""", encoding='utf-8')
    return html


def _chunks(items: list[str], count: int) -> list[list[str]]:
    count = max(1, int(count or 1))
    if not items:
        return []
    size = max(1, math.ceil(len(items) / count))
    return [items[i:i+size] for i in range(0, len(items), size)]


def _is_cucumber(root: Path, tests: list[str]) -> bool:
    return bool(tests) and all(t.lower().endswith('.feature') for t in tests) or (root / 'cucumber.js').exists() and any(t.lower().endswith('.feature') for t in tests)


def _build_command(root: Path, tests: list[str], browser: str, headed: bool) -> str:
    quoted = ' '.join('"' + t.replace('"','') + '"' for t in tests)
    if _is_cucumber(root, tests):
        # Cucumber Playwright frameworks usually read HEADLESS/BROWSER from config/world.js.
        return f'set HEADLESS={"false" if headed else "true"}&& set BROWSER={browser or "chromium"}&& npx --no-install cucumber-js {quoted} --format progress-bar --format json:reports/cucumber-json/cucumber-aiqa.json --format html:reports/html-report/cucumber-report.html'
    args = f'npx --no-install playwright test {quoted} --workers=1 --reporter=line,json,html'
    if browser and browser.lower() not in {'auto','default','all'}:
        args += f' --project={browser}'
    if headed:
        args += ' --headed'
    return args


def _read_selected_tests(framework_path: str, selected_tests: str) -> tuple[Path, list[str]]:
    from qa_pipeline.agents.existing_framework_control.controller import _resolve_framework_path, _find_files, _parse_target_patterns, _rel_to
    root = _resolve_framework_path(framework_path)
    tests = [x.replace('\\','/').strip() for x in _parse_target_patterns(selected_tests) if x.strip()]
    if not tests:
        latest = _safe_read(QA_CACHE_DIR / 'existing-framework' / 'last-executed-user-selection.json', {})
        tests = latest.get('selected_tests') or []
    if not tests:
        tests = [_rel_to(p, root) for p in _find_files(root, SPEC_SUFFIXES, limit=5000)]
    tests = sorted(dict.fromkeys([t for t in tests if t and not t.replace('\\','/').startswith('node_modules/')]))
    return root, tests


def _normalize_execution_target_mode(mode: str) -> str:
    m = str(mode or '').strip().lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'central': 'central_only',
        'central_vm': 'central_only',
        'local': 'central_only',
        'local_only': 'central_only',
        'master_only': 'central_only',
        'worker': 'workers_only',
        'workers': 'workers_only',
        'worker_only': 'workers_only',
        'remote_only': 'workers_only',
        'all': 'central_and_workers',
        'hybrid': 'central_and_workers',
        'central_workers': 'central_and_workers',
        'central_plus_workers': 'central_and_workers',
    }
    m = aliases.get(m, m)
    return m if m in {'central_only', 'workers_only', 'central_and_workers'} else 'central_and_workers'


def _match_agent(agent: dict[str, Any], token: str) -> bool:
    t = str(token or '').strip().lower()
    return t in {
        str(agent.get('agent_id') or '').lower(),
        str(agent.get('agent_name') or '').lower(),
        str(agent.get('hostname') or '').lower(),
        str(agent.get('ip_address') or '').lower(),
        str(agent.get('host') or '').lower(),
        str(agent.get('host_ip') or '').lower(),
    }


def _central_worker_record(name: str = 'Central-VM-Worker') -> dict[str, Any]:
    return {
        'agent_id': MASTER_AGENT_ID,
        'agent_name': name or 'Central-VM-Worker',
        'hostname': 'central-control-plane',
        'ip_address': '127.0.0.1',
        'host': '127.0.0.1',
        'status': 'online',
        'is_master_worker': True,
        'execution_location': 'central_vm',
    }


def _resolve_execution_workers(agent_ids: str, execution_target_mode: str, master_worker_name: str = 'Central-VM-Worker') -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mode = _normalize_execution_target_mode(execution_target_mode)
    online_agents = list_agents().get('agents') or []
    online_agents = [a for a in online_agents if a.get('status') == 'online']
    requested = [a.strip() for a in (agent_ids or '').replace('\n', ',').split(',') if a.strip()]
    if requested:
        selected = []
        for req in requested:
            if req.strip().lower() in {'master', 'local', 'central', 'central-vm', 'vm-1', MASTER_AGENT_ID.lower(), (master_worker_name or '').lower()}:
                continue
            for a in online_agents:
                if _match_agent(a, req) and a not in selected:
                    selected.append(a)
        online_agents = selected
    workers: list[dict[str, Any]] = []
    if mode in {'central_only', 'central_and_workers'}:
        workers.append(_central_worker_record(master_worker_name))
    if mode in {'workers_only', 'central_and_workers'}:
        workers.extend(online_agents)
    if not workers and mode != 'workers_only':
        workers.append(_central_worker_record(master_worker_name))
    return workers, online_agents


def create_distributed_plan(framework_path: str, selected_tests: str = '', browsers: str = 'chromium,firefox,webkit,msedge,chrome', shard_count: int = 5, agent_ids: str = '', worker_workspace_mode: str = 'central_shared_workspace', central_shared_framework_path: str = '', centralize_reports_and_ai_memory: bool = True, execution_target_mode: str = 'central_and_workers', master_worker_name: str = 'Central-VM-Worker') -> dict[str, Any]:
    root, tests = _read_selected_tests(framework_path, selected_tests)
    browser_list = [b.strip() for b in (browsers or '').replace('\n', ',').split(',') if b.strip()] or ['chromium']
    execution_target_mode = _normalize_execution_target_mode(execution_target_mode)
    workers, online_agents = _resolve_execution_workers(agent_ids, execution_target_mode, master_worker_name)
    shard_total = max(1, int(shard_count or len(browser_list) or len(workers) or 1))
    # In central-only mode, multiple shards can still execute in parallel on the central VM.
    # In workers mode, shards are mapped to the selected online worker agents.
    shards = []
    groups = _chunks(tests, shard_total) if workers else []
    for idx, group in enumerate(groups, start=1):
        browser = browser_list[(idx-1) % len(browser_list)]
        worker = workers[(idx-1) % len(workers)]
        shards.append({'shard_id': f'shard-{idx:02d}', 'browser': browser, 'tests': group, 'test_count': len(group), 'agent_id': worker.get('agent_id'), 'agent_name': worker.get('agent_name'), 'is_master_worker': bool(worker.get('is_master_worker')), 'worker_execution_location': worker.get('execution_location') or 'worker_vm'})
    plan = {'ok': bool(tests and shards), 'stage': 'node_hub_distributed_execution_plan_created', 'generated_at': _now(), 'framework_path': str(root), 'total_tests': len(tests), 'browsers': browser_list, 'execution_target_mode': execution_target_mode, 'agent_mode': 'central_vm_only' if execution_target_mode == 'central_only' else ('vm_worker_agents_only' if execution_target_mode == 'workers_only' else 'central_vm_plus_worker_agents'), 'worker_workspace_mode': worker_workspace_mode or 'central_shared_workspace', 'central_shared_framework_path': central_shared_framework_path or '', 'centralize_reports_and_ai_memory': bool(centralize_reports_and_ai_memory), 'source_of_truth': 'central_vm_framework_and_ai_memory', 'online_agents': online_agents, 'available_execution_workers': workers, 'shards': shards, 'message': (f'Node-hub plan created: {len(tests)} test(s) across {len(shards)} shard(s). Execution target mode: {execution_target_mode}.' if shards else f'No execution workers resolved for mode {execution_target_mode}. Start worker agents or choose Central VM only / Central VM + workers.')}
    _write(CENTRAL_REPORT_DIR / 'distributed-execution-plan.json', plan)
    try:
        local_reports = _framework_local_reports_dir(str(root)); local_reports.mkdir(parents=True, exist_ok=True)
        _write(local_reports / 'distributed-execution-plan.json', plan)
        plan['framework_plan_path'] = str(local_reports / 'distributed-execution-plan.json')
    except Exception as exc:
        plan['framework_plan_warning'] = f'{type(exc).__name__}: {exc}'
    plan['central_plan_path'] = str(CENTRAL_REPORT_DIR / 'distributed-execution-plan.json')
    plan['framework_report_folder'] = str(_framework_local_reports_dir(str(root)))
    log_event('distributed_execution', plan['message'], status='ok' if tests else 'warning', progress=100, details={'shards': len(shards), 'tests': len(tests), 'framework_report_folder': plan.get('framework_report_folder')})
    return plan


def _empty_run_state(run_id: str, plan: dict[str, Any]) -> dict[str, Any]:
    return {'ok': True, 'run_id': run_id, 'stage': 'distributed_node_hub_execution_started', 'generated_at': _now(), 'framework_path': plan.get('framework_path'), 'plan': plan, 'shard_results': [], 'parallel_rca_events': [], 'message': 'Distributed node-hub execution started. Failed shard RCA/self-healing triage begins as soon as a shard completes.'}


def _save_run_state(summary: dict[str, Any]) -> None:
    framework_path = str(summary.get('framework_path') or '')
    run_id = str(summary.get('run_id') or 'latest')
    for d in [_central_run_dir(framework_path, run_id), _framework_run_dir(framework_path, run_id)]:
        try:
            d.mkdir(parents=True, exist_ok=True)
            _write(d / 'run-state.json', summary)
        except Exception as exc:
            summary.setdefault('history_warnings', []).append(f'{d}: {type(exc).__name__}: {exc}')
    try:
        _write(_framework_local_reports_dir(framework_path) / 'active-distributed-run.json', summary)
        _write(CENTRAL_REPORT_DIR / 'active-distributed-run.json', summary)
    except Exception:
        pass


def _extract_failed_specs_from_text(text: str) -> list[str]:
    failed = set()
    for m in re.finditer(r'([A-Za-z]:)?[^\n\r:]*?(?:tests|features)[/\\][^\n\r:]+?\.(?:specs?|test)\.(?:ts|js|mjs|cjs)|(?:features[/\\][^\n\r:]+?\.feature)', text or '', flags=re.I):
        val = m.group(0).replace('\\','/').strip(' "\'()[]')
        idx = min([i for i in [val.lower().find('/tests/'), val.lower().find('tests/'), val.lower().find('/features/'), val.lower().find('features/')] if i >= 0] or [0])
        failed.add(val[idx:].lstrip('/'))
    return sorted(failed)


def _agentic_rca_for_shard(shard_result: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(shard_result, ensure_ascii=False)
    failed_specs = _extract_failed_specs_from_text(text)
    status = shard_result.get('status') or ('failed' if shard_result.get('return_code') else 'passed')
    if not failed_specs and status == 'failed':
        failed_specs = list(shard_result.get('tests') or [])
    classification = 'passed'
    if status == 'failed':
        low = text.lower()
        if 'timeout' in low: classification = 'timeout_or_slow_aut'
        elif 'strict mode violation' in low or 'locator' in low or 'not found' in low: classification = 'locator_or_dom_change'
        elif 'expect' in low or 'assert' in low: classification = 'assertion_or_product_behavior_drift'
        elif 'net::' in low or 'econn' in low or 'certificate' in low: classification = 'environment_network_or_certificate'
        else: classification = 'framework_or_application_failure'
    return {'generated_at': _now(), 'shard_id': shard_result.get('shard_id'), 'agent_id': shard_result.get('agent_id'), 'agent_name': shard_result.get('agent_name'), 'browser': shard_result.get('browser'), 'status': status, 'failed_specs': failed_specs, 'classification': classification, 'parallel_action': 'RCA triage created immediately after shard completion; self-healing can use this before the full distributed run completes.'}


def handle_distributed_agent_completion(job: dict[str, Any]) -> dict[str, Any]:
    meta = job.get('metadata') or {}
    framework_path = meta.get('framework_path') or job.get('working_dir') or ''
    run_id = meta.get('run_id') or 'unknown-run'
    shard = meta.get('shard') or {}
    shard_result = {**shard, 'mode': 'vm_worker_agent', 'job_id': job.get('job_id'), 'agent_id': job.get('agent_id'), 'status': 'passed' if job.get('return_code') == 0 else 'failed', 'return_code': job.get('return_code'), 'stdout_tail': job.get('stdout_tail'), 'stderr_tail': job.get('stderr_tail'), 'completed_at_epoch_ms': job.get('completed_at_epoch_ms')}
    rca = _agentic_rca_for_shard(shard_result)
    # Load and update run state from central or framework folder.
    state_path = _central_run_dir(framework_path, run_id) / 'run-state.json'
    state = _safe_read(state_path, {}) or _safe_read(_framework_run_dir(framework_path, run_id) / 'run-state.json', {}) or {'run_id': run_id, 'framework_path': framework_path, 'plan': {'shards': []}, 'shard_results': [], 'parallel_rca_events': []}
    existing = [r for r in state.get('shard_results', []) if r.get('shard_id') != shard_result.get('shard_id')]
    existing.append(shard_result)
    state['shard_results'] = sorted(existing, key=lambda x: x.get('shard_id') or '')
    state.setdefault('parallel_rca_events', []).append(rca)
    total = len((state.get('plan') or {}).get('shards') or [])
    completed = len(state['shard_results'])
    state['stage'] = 'distributed_node_hub_execution_completed' if total and completed >= total else 'distributed_node_hub_execution_in_progress'
    state['ok'] = all(r.get('status') in {'passed','queued','running'} for r in state.get('shard_results', []))
    state['message'] = f'{completed}/{total or "?"} shard(s) completed. Parallel RCA events: {len(state.get("parallel_rca_events") or [])}.'
    _save_run_state(state)
    write_distributed_report(state)
    append_execution_history(framework_path, {'type': 'parallel_shard_rca', 'run_id': run_id, 'shard_result': shard_result, 'parallel_rca': rca}, mirror_to_framework=True)
    log_event('distributed_execution', f"Parallel RCA completed for {shard_result.get('shard_id')}", status='warning' if shard_result.get('status') == 'failed' else 'ok', progress=100, details=rca)
    return {'ok': True, 'run_id': run_id, 'parallel_rca': rca}


def run_distributed_plan(framework_path: str, selected_tests: str = '', browsers: str = 'chromium,firefox,webkit,msedge,chrome', shard_count: int = 5, agent_ids: str = '', headed: bool = True, run_on_agents: bool = True, worker_workspace_mode: str = 'central_shared_workspace', central_shared_framework_path: str = '', centralize_reports_and_ai_memory: bool = True, execution_target_mode: str = 'central_and_workers', master_worker_name: str = 'Central-VM-Worker') -> dict[str, Any]:
    plan = create_distributed_plan(framework_path, selected_tests, browsers, shard_count, agent_ids, worker_workspace_mode, central_shared_framework_path, centralize_reports_and_ai_memory, execution_target_mode, master_worker_name)
    root = Path(plan['framework_path'])
    run_id = 'run-' + _now_id()
    summary = _empty_run_state(run_id, plan)
    _save_run_state(summary)
    log_event('distributed_execution', 'Distributed node-hub execution started.', status='running', progress=10, details={'run_id': run_id, 'shards': len(plan.get('shards') or [])})

    def run_local_shard(shard: dict[str, Any]) -> dict[str, Any]:
        from qa_pipeline.agents.existing_framework_control.controller import execute_existing_framework
        result = execute_existing_framework(framework_path=str(root), project=shard.get('browser') or 'auto', headed=headed, targets='\n'.join(shard['tests']), execution_mode='distributed_local_shard', shards=1, use_mcp_assist=True)
        sr = {**shard, 'mode': 'local_vm_parallel_shard', 'execution': result, 'status': 'passed' if result.get('ok') else 'failed'}
        sr['parallel_rca'] = _agentic_rca_for_shard(sr)
        return sr

    futures = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(plan.get('shards') or []), 8))) as pool:
        for shard in plan.get('shards') or []:
            command = _build_command(root, shard['tests'], shard.get('browser') or 'auto', headed)
            if run_on_agents and shard.get('agent_id') and not shard.get('is_master_worker'):
                agent = next((a for a in (plan.get('online_agents') or []) if a.get('agent_id') == shard.get('agent_id')), {})
                worker_visible_root, workspace_note = resolve_worker_framework_root(central_framework_path=str(root), worker=agent, mode=str(plan.get('worker_workspace_mode') or 'central_shared_workspace'), central_shared_framework_path=str(plan.get('central_shared_framework_path') or ''))
                command_with_env = with_unique_artifact_env(command, run_id=run_id, worker_id=str(shard.get('agent_id') or shard.get('agent_name') or 'worker'), phase=str(shard.get('shard_id') or 'shard'), attempt=0, test_path='shard')
                command_with_env, job_cwd = wrap_command_for_worker_path(command_with_env, worker_visible_root, fallback_working_dir=str(agent.get('workspace_root') or 'C:\\'))
                metadata = {'run_id': run_id, 'framework_path': str(root), 'central_framework_path': str(root), 'worker_visible_framework_root': worker_visible_root, 'workspace_note': workspace_note, 'worker_workspace_mode': plan.get('worker_workspace_mode'), 'shard': shard, 'parallel_rca': True, 'headed': headed}
                job = create_agent_job(shard['agent_id'], command=command_with_env, working_dir=job_cwd, job_type='distributed_playwright_shard_agentic', created_by='distributed_gui', metadata=metadata, timeout_seconds=7200)
                summary['shard_results'].append({**shard, 'mode': 'vm_worker_agent_job', 'job': job, 'command': command, 'status': 'queued'})
                log_event('distributed_execution', f"Queued {shard['shard_id']} on {shard.get('agent_name')} for parallel VM execution.", status='running', progress=30, details={'command': command, 'run_id': run_id})
            else:
                futures.append(pool.submit(run_local_shard, shard))
        for fut in as_completed(futures):
            sr = fut.result()
            summary['shard_results'].append(sr)
            summary.setdefault('parallel_rca_events', []).append(sr.get('parallel_rca') or {})
            _save_run_state(summary)
    summary['stage'] = 'distributed_node_hub_execution_started_or_completed'
    summary['ok'] = all(r.get('status') in {'queued','passed'} for r in summary.get('shard_results', []))
    summary['message'] = 'Distributed node-hub run launched. VM worker shards run asynchronously; local fallback shards completed now. Parallel RCA starts as soon as each shard finishes.'
    report_info = write_distributed_report(summary)
    primary_report = report_info.get('framework_html_report') or report_info.get('central_html_report')
    append_execution_history(str(root), {'type': 'distributed_node_hub_execution', **summary, 'html_report': primary_report, 'framework_html_report': report_info.get('framework_html_report'), 'central_html_report': report_info.get('central_html_report')}, mirror_to_framework=True)
    log_event('distributed_execution', 'Distributed node-hub report generated.', status='done' if summary['ok'] else 'warning', progress=100, details={'framework_report': report_info.get('framework_html_report'), 'central_mirror_report': report_info.get('central_html_report')})
    root_url_path = str(root).replace("\\", "/")
    return {**summary, 'html_report': primary_report, 'framework_html_report': report_info.get('framework_html_report'), 'central_html_report': report_info.get('central_html_report'), 'framework_report_folder': str(_framework_local_reports_dir(str(root))), 'html_report_url': '/api/module2/framework-artifact/distributed-report?framework_path=' + root_url_path, 'central_mirror_report_url': '/artifacts/reports/existing-framework/distributed-execution-report.html'}


def get_distributed_run_status(framework_path: str = '', run_id: str = '') -> dict[str, Any]:
    framework_path = str(framework_path or '')
    candidates = []
    if run_id and framework_path:
        candidates += [_central_run_dir(framework_path, run_id) / 'run-state.json', _framework_run_dir(framework_path, run_id) / 'run-state.json']
    if framework_path:
        candidates += [_framework_local_reports_dir(framework_path) / 'active-distributed-run.json']
    candidates += [CENTRAL_REPORT_DIR / 'active-distributed-run.json']
    for p in candidates:
        data = _safe_read(p, {})
        if data:
            write_distributed_report(data)
            return {'ok': True, 'run_state': data, 'message': data.get('message') or 'Distributed run state loaded.'}
    return {'ok': False, 'message': 'No active distributed run state found yet.'}


def write_distributed_report(summary: dict[str, Any]) -> dict[str, str]:
    CENTRAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in summary.get('shard_results') or []:
        rca = s.get('parallel_rca') or {}
        if not rca and s.get('job'):
            rca = {'note': 'VM worker job is queued/running. RCA will appear after the agent completes this shard.'}
        rows.append(f"<tr><td>{s.get('shard_id')}</td><td>{s.get('agent_name') or s.get('agent_id') or 'local VM'}</td><td>{s.get('browser')}</td><td>{s.get('test_count')}</td><td>{s.get('status')}</td><td><pre>{'<br/>'.join(s.get('tests') or [])}</pre></td><td><pre>{json.dumps(rca, indent=2, ensure_ascii=False)[:4000]}</pre></td><td><pre>{json.dumps(s.get('job') or s.get('execution') or {}, indent=2, ensure_ascii=False)[:4000]}</pre></td></tr>")
    rca_rows = []
    for r in summary.get('parallel_rca_events') or []:
        rca_rows.append(f"<li><b>{r.get('shard_id')}</b> / {r.get('agent_name') or r.get('agent_id')}: {r.get('classification')} — failed specs: {', '.join(r.get('failed_specs') or [])}</li>")
    framework_path = str(summary.get('framework_path') or '')
    framework_report = ''
    central_report = CENTRAL_REPORT_DIR / 'distributed-execution-report.html'
    report_body = f"""<!doctype html><html><head><meta charset='utf-8'/><title>Distributed Node-Hub Execution Report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;background:#f8fafc;margin:24px;color:#111827}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{border:1px solid #cbd5e1;padding:8px;vertical-align:top}}th{{background:#312e81;color:white}}pre{{white-space:pre-wrap;max-height:260px;overflow:auto;background:#0f172a;color:#d1fae5;padding:8px;border-radius:6px}}.note{{background:#ecfeff;border:1px solid #67e8f9;padding:12px;border-radius:10px}}.warn{{background:#fff7ed;border:1px solid #fb923c;padding:12px;border-radius:10px}}</style></head><body><h1>Distributed Node-Hub Execution Report</h1><div class='note'><b>Architecture:</b> Central VM acts as hub/control plane and source-of-truth for framework/RAG/RCA/self-healing/reports. VM/VDI runner agents act as browser/test workers. Shards are queued to workers; RCA starts as soon as each shard completes, not only after the full run.</div><p>{summary.get('message')}</p><p><b>Run ID:</b> {summary.get('run_id')} &nbsp; <b>Framework:</b> {framework_path}</p><p><b>Total tests:</b> {(summary.get('plan') or {}).get('total_tests')} &nbsp; <b>Shards:</b> {len((summary.get('plan') or {}).get('shards') or [])} &nbsp; <b>Completed/queued rows:</b> {len(summary.get('shard_results') or [])}</p><div class='warn'><h2>Parallel RCA/self-healing triage</h2><ul>{''.join(rca_rows) or '<li>No parallel RCA events yet. Refresh after VM worker shards complete.</li>'}</ul></div><table><thead><tr><th>Shard</th><th>Worker VM/VDI</th><th>Browser</th><th>Tests</th><th>Status</th><th>Test Scripts</th><th>Parallel RCA</th><th>Execution/Job Details</th></tr></thead><tbody>{''.join(rows) or '<tr><td colspan="8">No shard results found.</td></tr>'}</tbody></table></body></html>"""
    central_report.write_text(report_body, encoding='utf-8')
    try:
        if framework_path:
            local_reports = _framework_local_reports_dir(framework_path)
            local_reports.mkdir(parents=True, exist_ok=True)
            framework_file = local_reports / 'distributed-execution-report.html'
            framework_file.write_text(report_body, encoding='utf-8')
            _write(local_reports / 'distributed-execution-report.json', summary)
            framework_report = str(framework_file)
    except Exception as exc:
        summary['framework_report_warning'] = f'{type(exc).__name__}: {exc}'
    try:
        _write(CENTRAL_REPORT_DIR / 'distributed-execution-report.json', summary)
    except Exception:
        pass
    return {'framework_html_report': framework_report, 'central_html_report': str(central_report)}
