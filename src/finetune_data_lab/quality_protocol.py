"""Explicit-policy quality protocol; frozen historical evaluators stay unchanged.

This version retains durable once-only dispatch/cache/ledger/event proofs while
request fingerprints use an instance policy, never mutable module globals.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ValidationError
from .ai import BudgetExceeded, ModelError
from .codex_backend import CodexRunner
from .inference import InstrumentedRunner, public_model_provenance
from .models import ImageRef, Settings
from .storage import RunLock, digest, read_json, write_json
from . import uls_voi_quality as legacy

VERSION = "explicit-policy-quality-protocol-1"


@dataclass(frozen=True)
class Policy:
    version: str
    question: str
    system: str
    schema: type[BaseModel]
    implementation_files: tuple[str, ...]
    contract_data: dict

    def contract(self):
        return {**self.contract_data, "version": self.version, "engine_version": VERSION,
            "question": self.question, "system": self.system,
            "response_schema": self.schema.model_json_schema(),
            "implementation_sha256": {n: legacy.batch._hash(Path(__file__).with_name(n)) for n in self.implementation_files},
            "parent_quality_contract": legacy.contract()}


def snapshot(root):
    root = legacy._path(root)
    pins = legacy.trial._snapshot(root)
    return {n: {**p, "mode": (root / n).stat().st_mode & 0o7777}
            for n, p in pins.items() if n != ".run.lock"}


class Protocol:
    def __init__(self, policy: Policy, *, context: dict, protected_roots: dict,
                 report_extension: Callable[[list, dict], dict]):
        self.policy = policy
        self.context = json.loads(json.dumps(context, sort_keys=True))
        self.protected_roots = protected_roots
        self.report_extension = report_extension

    def contract(self):
        return self.policy.contract()

    def _unchanged(self, pins, roots, frozen_contract):
        legacy._unchanged(pins, roots, frozen_contract["parent_quality_contract"])
        if (self.contract() != frozen_contract or any(snapshot(Path(p)) != files for p, files in self.protected_roots.items()) or any({n: (Path(root) / n).stat().st_mode & 0o7777 for n in modes} != modes for root, modes in pins["asset_modes"].items())):
            raise ValueError("Policy implementation or protected baseline changed")

    def _inputs(self, *args):
        refs, pins, roots = legacy._inputs(*args)
        pins["asset_modes"] = {str(root): {n: (root / n).stat().st_mode & 0o7777
            for n in pins[group]} for root, group in zip(roots[:2], ("source_files", "package_files"))}
        if self.context.get("baseline_references_sha256") != digest(refs) or self.context.get("baseline_selected_ids") != [r["id"] for r in refs]:
            raise ValueError("Policy references must exactly match authenticated baseline before dispatch")
        return refs, pins, roots

    def _report(self, request, state, refs, run, identity):
        report = legacy._report(request, state, refs, run, identity)
        report.update(version=self.policy.version, engine_version=VERSION,
            policy_context=self.context, policy_contract=self.contract())
        extension = self.report_extension(refs, report)
        if set(extension) & set(report):
            raise ValueError("Policy extension cannot override authoritative audit fields")
        return report | extension

    def _user(self):
        return json.dumps({'question': self.policy.question}, ensure_ascii=False)

    def _event_hash(self, ref):
        return digest({'role': 'visual_judge', 'system': self.policy.system, 'user': self._user(), 'schema': self.policy.schema.model_json_schema(), 'images': [ref['image_sha256']]})

    def _key(self, ref, settings, identity):
        return digest({'version': identity['model_provenance']['visual_judge']['adapter_version'], 'role': 'visual_judge', 'system': self.policy.system, 'user': self._user(), 'schema': self.policy.schema.model_json_schema(), 'images': [ref['image_sha256']], 'model': settings.codex_judge_model, 'adapter': 1})

    def _events(self, ref, slot, run):
        records = [e for e in legacy._inference_events(run) if e.get('id') == slot.get('event_id')]
        starts = [e for e in records if e.get('event') == 'started']
        ends = [e for e in records if e.get('event') == 'finished']
        if len(starts) > 1 or len(ends) > 1 or any((e.get('role') != 'visual_judge' for e in records)) or (starts and starts[0].get('request_sha256') != self._event_hash(ref)) or (ends and (not starts)):
            raise ValueError('Quality inference event identity differs')
        return (starts, ends)

    def _proof(self, run, ref, slot, settings, identity, payload):
        starts, ends = self._events(ref, slot, run)
        if len(starts) != 1 or len(ends) != 1 or ends[0].get('status') != 'complete':
            raise ValueError('Quality response lacks completed inference event')
        result = {'start_sha256': digest(starts[0]), 'end_sha256': digest(ends[0])}
        if identity['validation_mode'] == 'fixture':
            return result | {'mode': 'synthetic_fixture_not_live_acceptance'}
        key = self._key(ref, settings, identity)
        cache = run / 'agent_cache' / (key + '.json')
        ledger = legacy._codex_ledger(run)
        attempts = [a for a in ledger['attempts'] if a.get('request') == key]
        if len(attempts) != 1 or attempts[0].get('role') != 'visual_judge' or attempts[0].get('status') != 'complete' or (not attempts[0].get('accounted')) or (not cache.is_file()) or (read_json(cache) != payload):
            raise ValueError('Quality original cache/attempt payload differs')
        return result | {'mode': 'Codex_cache_attempt_event', 'key': key, 'cache_sha256': legacy.batch._hash(cache), 'attempt_sha256': digest(attempts[0])}

    def _receipt(self, run, ref, slot, settings, identity, payload):
        self.policy.schema.model_validate(payload, strict=True)
        receipt = {'request_sha256': slot['request_sha256'], 'parsed_response': payload, 'response_sha256': digest(payload), 'backend_evidence': self._proof(run, ref, slot, settings, identity, payload)}
        write_json(legacy._response_path(run, ref), receipt)
        return receipt

    def _check(self, state, request, refs, run, settings, identity):
        if state.get('fingerprint') != request['fingerprint'] or list(state.get('slots', {})) != sorted((r['id'] for r in refs)):
            raise ValueError('Quality checkpoint identity differs')
        if identity is not None:
            legacy._validate_identity(identity, settings, run)
        event_ids = []
        for ref in refs:
            slot = state['slots'][ref['id']]
            if slot.get('request_sha256') != self._event_hash(ref) or slot.get('state') not in {'pending', 'dispatched', 'complete', 'missing'}:
                raise ValueError('Quality slot identity differs')
            image = run / 'inputs' / (ref['image_sha256'] + '.png')
            if not image.is_file() or image.is_symlink() or legacy.batch._hash(image) != ref['image_sha256']:
                raise ValueError('Quality neutral clean image changed')
            path = legacy._response_path(run, ref)
            if slot['state'] == 'pending' and (path.exists() or 'event_id' in slot):
                raise ValueError('Quality undispatched slot has response/event evidence')
            if 'event_id' in slot:
                if type(slot['event_id']) is not int or slot['event_id'] in event_ids:
                    raise ValueError('Quality event dispatch reused')
                event_ids.append(slot['event_id'])
            starts, ends = self._events(ref, slot, run) if 'event_id' in slot else ([], [])
            if slot['state'] == 'missing' and (path.exists() or ('event_id' in slot and (len(ends) != 1 or ends[0].get('status') != 'BudgetExceeded' or ends[0].get('model_calls') != 0))):
                raise ValueError('Quality missing slot contradicts original inference evidence')
            if path.exists():
                if identity is None or slot['state'] not in {'dispatched', 'complete'}:
                    raise ValueError('Quality orphan response')
                receipt = read_json(path)
                payload = receipt['parsed_response']
                expected = {'request_sha256': slot['request_sha256'], 'parsed_response': payload, 'response_sha256': digest(payload), 'backend_evidence': self._proof(run, ref, slot, settings, identity, payload)}
                if receipt != expected or (slot['state'] == 'complete' and slot.get('prediction') != legacy._prediction(ref, payload)):
                    raise ValueError('Quality response/checkpoint binding differs')
            elif slot['state'] == 'complete':
                reason = slot.get('prediction', {}).get('error_reason')
                if any((e.get('status') == 'complete' for e in ends)):
                    raise ValueError('Quality failure cannot erase completed model response')
                allowed = {'model_error': {'ModelError', 'ValidationError'}, 'budget_after_consumption': {'BudgetExceeded'}}
                if reason != 'interrupted_unknown_consumption' and (len(ends) != 1 or ends[0].get('status') not in allowed.get(reason, set())):
                    raise ValueError('Quality failure lacks matching original event')
                if reason == 'interrupted_unknown_consumption' and ends and (ends[0].get('status') in {'ModelError', 'ValidationError', 'BudgetExceeded'}):
                    raise ValueError('Quality known failure cannot be relabeled unknown consumption')
                if slot.get('prediction') != {'id': ref['id'], 'status': 'error', 'error_reason': reason}:
                    raise ValueError('Quality invalid nonresponse slot')
        if not {e['id'] for e in legacy._inference_events(run)} <= set(event_ids):
            raise ValueError('Quality has unbound inference events')
        if identity is not None and identity['validation_mode'] == 'live':
            ledger = legacy._codex_ledger(run)
            keyed = {self._key(r, settings, identity): r for r in refs}
            seen = set()
            for attempt in ledger['attempts']:
                key = attempt.get('request')
                if key not in keyed or key in seen or attempt.get('role') != 'visual_judge' or (attempt.get('attempt', 0) != 0):
                    raise ValueError('Quality unbound or repeated backend attempt')
                seen.add(key)
                slot = state['slots'][keyed[key]['id']]
                if slot['state'] in {'pending', 'missing'}:
                    raise ValueError('Quality undispatched row has a consumed backend attempt')
                _, ends = self._events(keyed[key], slot, run)
                if ends and attempt.get('accounted'):
                    usage = attempt.get('usage', [])
                    expected = {'model_calls': 1, 'cache_hits': 0, 'input_tokens': sum((u['input_tokens'] for u in usage)), 'output_tokens': sum((u['output_tokens'] for u in usage))}
                    expected['total_tokens'] = expected['input_tokens'] + expected['output_tokens'] + attempt.get('conservative_token_charge', 0)
                    if any((ends[0].get(k, 0) != v for k, v in expected.items())):
                        raise ValueError('Quality inference usage differs from original attempt')
            if identity['runner_origin'] == 'configured_backend':
                commands = run / 'command_evidence.jsonl'
                if len(ledger['attempts']) and (not commands.exists()):
                    raise ValueError('Quality configured Codex lacks command isolation evidence')
                records = [json.loads(l) for l in commands.read_text().splitlines()] if commands.exists() else []
                if len(records) != len(ledger['attempts']):
                    raise ValueError('Quality command evidence count differs from backend attempts')
                for record, attempt in zip(records, ledger['attempts'], strict=True):
                    argv = record.get('argv', [])
                    ref = keyed[attempt['request']]
                    try:
                        directory = Path(argv[argv.index('--cd') + 1])
                        schema_path, output_path = (directory / 'schema.json', directory / 'response.json')
                        isolated_image = directory / 'image-0.png'
                        command_runner = object.__new__(CodexRunner)
                        command_runner.settings = settings
                        expected = CodexRunner._command(command_runner, directory, schema_path, output_path, 'visual_judge', [isolated_image])
                        expected.insert(2, '--strict-config')
                        expected[-1:-1] = ['-c', 'project_doc_max_bytes=0']
                    except (ValueError, IndexError, TypeError):
                        raise ValueError('Quality invalid Codex command evidence') from None
                    if record.get('role') != 'visual_judge' or record.get('image_sha256') != [ref['image_sha256']] or argv != expected or (directory.parent != run) or (not directory.name.startswith('agent-')) or ('--strict-config' not in argv) or ('--ignore-user-config' not in argv) or ('--ephemeral' not in argv) or (argv[-1:] != ['-']) or (argv.count('project_doc_max_bytes=0') != 1) or any((x not in argv for x in ('web_search="disabled"', 'mcp_servers={}', 'read-only'))) or any((not any((argv[i:i + 2] == ['--disable', feature] for i in range(len(argv) - 1))) for feature in ('shell_tool', 'apps', 'plugins', 'multi_agent', 'browser_use', 'computer_use', 'image_generation', 'hooks', 'unbounded_connection_retries'))):
                        raise ValueError('Quality Codex command isolation policy differs')

    def _finalize(self, run, request, state, refs, identity):
        report = self._report(request, state, refs, run, identity)
        write_json(run / 'report.json', report)
        (run / 'results.jsonl').write_text(''.join((json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in report['rows'])))
        write_json(run / 'completion.json', {'fingerprint': request['fingerprint'], 'artifacts': legacy._inventory(run)})
        return report

    def run_quality(self, acquisition, candidates, official_split, benchmark_manifest, package, run_dir, settings: Settings, *, resume=False, runner_factory=None):
        """Dispatch each fixed clean image at most once; restore without repurchasing."""
        legacy._settings(settings)
        refs, pins, roots = self._inputs(acquisition, candidates, official_split, benchmark_manifest, package)
        run = legacy._path(run_dir)
        if any((run == p or run.is_relative_to(p) or p.is_relative_to(run) for p in (*roots, *(Path(p) for p in self.protected_roots)))):
            raise ValueError('Quality run and input assets must be isolated')
        request = {'policy_context': self.context, 'protected_inputs': self.protected_roots, 'contract': self.contract(), 'inputs': pins, 'source_paths': list(map(str, roots)), 'settings_sha256': digest(settings.model_dump(mode='json')), 'runner_origin': 'factory_injected' if runner_factory else 'configured_backend', 'selected_ids': [r['id'] for r in refs], 'references_sha256': digest(refs), 'budget': {'max_calls': settings.max_model_calls, 'max_reported_tokens': settings.max_total_tokens, 'retries': 0, 'timeout_seconds': settings.codex_timeout_seconds}}
        request['fingerprint'] = digest(request)
        with RunLock(run):
            if (run / 'invocation.json').exists():
                if not resume or read_json(run / 'invocation.json') != request:
                    raise ValueError('Quality resume requires identical inputs, settings, prompts and code')
            else:
                if any((p.name != '.run.lock' for p in run.iterdir())):
                    raise ValueError('Quality orphan output artifacts')
                write_json(run / 'invocation.json', request)
                for ref in refs:
                    image = run / 'inputs' / (ref['image_sha256'] + '.png')
                    image.parent.mkdir(exist_ok=True)
                    image.write_bytes(Path(ref['image']).read_bytes())
            state_path = run / 'state.json'
            state = read_json(state_path) if state_path.exists() else {'fingerprint': request['fingerprint'], 'model_usage': {}, 'slots': {r['id']: {'state': 'pending', 'request_sha256': self._event_hash(r)} for r in refs}}
            if not state_path.exists():
                write_json(state_path, state)
            provenance = run / 'model_provenance.json'
            identity = read_json(provenance) if provenance.exists() else None
            self._check(state, request, refs, run, settings, identity)
            if (run / 'completion.json').exists():
                self._unchanged(pins, roots, request['contract'])
                completed = self._verified(run, request, state, refs, settings, identity)
                self._unchanged(pins, roots, request['contract'])
                return completed
            owned = (runner_factory or legacy.DetectionCodexRunner)(settings, run)
            runner = InstrumentedRunner(owned, run)
            observed = {'model_provenance': public_model_provenance(settings, runner), 'validation_mode': 'fixture' if runner.stats.get('backend') == 'fixture' else 'live', 'runner_origin': request['runner_origin']}
            try:
                legacy._validate_identity(observed, settings, run)
                if identity is not None and identity != observed:
                    raise ValueError('Quality backend/model provenance changed')
                identity = observed
                write_json(provenance, identity)
                if any((runner.stats.get(k, 0) < state['model_usage'].get(k, 0) for k in ('model_calls', 'total_tokens'))):
                    raise ValueError('Quality backend accounting reset')
                budget_stopped = False
                for ref in refs:
                    slot = state['slots'][ref['id']]
                    if slot['state'] in {'complete', 'missing'}:
                        continue
                    if slot['state'] == 'dispatched':
                        path = legacy._response_path(run, ref)
                        if not path.exists() and identity['validation_mode'] == 'live':
                            _, ends = self._events(ref, slot, run)
                            if ends and ends[0].get('status') == 'complete':
                                cache = run / 'agent_cache' / (self._key(ref, settings, identity) + '.json')
                                if not cache.is_file():
                                    raise ValueError('Completed quality event lost original cache')
                                self._receipt(run, ref, slot, settings, identity, read_json(cache))
                        prediction = legacy._prediction(ref, read_json(path)['parsed_response']) if path.exists() else {'id': ref['id'], 'status': 'error', 'error_reason': 'interrupted_unknown_consumption'}
                        if not path.exists():
                            _, ends = self._events(ref, slot, run)
                            status = ends[0].get('status') if ends else None
                            if status in {'ModelError', 'ValidationError'}:
                                prediction['error_reason'] = 'model_error'
                            elif status == 'BudgetExceeded':
                                if ends[0].get('model_calls', 0) > 0:
                                    prediction['error_reason'] = 'budget_after_consumption'
                                else:
                                    slot.update(state='missing', missing_reason='model_budget_exhausted')
                                    budget_stopped = True
                                    state['model_usage'] = dict(runner.stats)
                                    write_json(state_path, state)
                                    continue
                        if not any(self._events(ref, slot, run)):
                            slot.pop('event_id', None)
                        slot.update(state='complete', prediction=prediction)
                        state['model_usage'] = dict(runner.stats)
                        write_json(state_path, state)
                        continue
                    usage = runner.stats
                    if budget_stopped or usage.get('model_calls', 0) >= settings.max_model_calls or usage.get('total_tokens', 0) >= settings.max_total_tokens:
                        slot.update(state='missing', missing_reason='model_budget_exhausted')
                        continue
                    self._unchanged(pins, roots, request['contract'])
                    slot.update(state='dispatched', event_id=len(runner.events))
                    state['model_usage'] = dict(usage)
                    write_json(state_path, state)
                    try:
                        image = run / 'inputs' / (ref['image_sha256'] + '.png')
                        response = runner.structured('visual_judge', self.policy.system, self._user(), self.policy.schema, images=[ImageRef(path=str(image), sha256=ref['image_sha256'])])
                        payload = response.model_dump(mode='json')
                        self._receipt(run, ref, slot, settings, identity, payload)
                        slot.update(state='complete', prediction=legacy._prediction(ref, payload))
                    except (ModelError, ValidationError):
                        slot.update(state='complete', prediction={'id': ref['id'], 'status': 'error', 'error_reason': 'model_error'})
                    except BudgetExceeded:
                        budget_stopped = True
                        if runner.stats.get('model_calls', 0) > usage.get('model_calls', 0):
                            slot.update(state='complete', prediction={'id': ref['id'], 'status': 'error', 'error_reason': 'budget_after_consumption'})
                        else:
                            slot.update(state='missing', missing_reason='model_budget_exhausted')
                    finally:
                        state['model_usage'] = dict(runner.stats)
                        write_json(state_path, state)
                state['model_usage'] = dict(runner.stats)
                write_json(state_path, state)
                self._unchanged(pins, roots, request['contract'])
                self._check(state, request, refs, run, settings, identity)
                legacy._validate_saved_usage(state, run, settings, identity)
                return self._finalize(run, request, state, refs, identity)
            finally:
                runner.close()

    def _verified(self, run, request, state, refs, settings, identity):
        if identity is None or read_json(run / 'completion.json') != {'fingerprint': request['fingerprint'], 'artifacts': legacy._inventory(run)}:
            raise ValueError('Quality completed artifact integrity differs')
        legacy._validate_saved_usage(state, run, settings, identity)
        expected = self._report(request, state, refs, run, identity)
        if read_json(run / 'report.json') != expected or (run / 'results.jsonl').read_text() != ''.join((json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in expected['rows'])):
            raise ValueError('Quality report/results disagree with original evidence')
        return expected

    def verify_quality(self, acquisition, candidates, official_split, benchmark_manifest, package, run_dir, settings: Settings):
        """Read-only complete-run verification; never construct a runner or call Codex."""
        legacy._settings(settings)
        refs, pins, roots = self._inputs(acquisition, candidates, official_split, benchmark_manifest, package)
        run = legacy._path(run_dir)
        request = read_json(run / 'invocation.json')
        unsigned = {k: v for k, v in request.items() if k != 'fingerprint'}
        if request.get('policy_context') != self.context or request.get('protected_inputs') != self.protected_roots or set(request) != {'policy_context', 'protected_inputs', 'contract', 'inputs', 'source_paths', 'settings_sha256', 'runner_origin', 'selected_ids', 'references_sha256', 'budget', 'fingerprint'} or request.get('budget') != {'max_calls': settings.max_model_calls, 'max_reported_tokens': settings.max_total_tokens, 'retries': 0, 'timeout_seconds': settings.codex_timeout_seconds} or request.get('fingerprint') != digest(unsigned) or (request.get('contract') != self.contract()) or (request.get('inputs') != pins) or (request.get('source_paths') != list(map(str, roots))) or (request.get('settings_sha256') != digest(settings.model_dump(mode='json'))) or (request.get('selected_ids') != [r['id'] for r in refs]) or (request.get('references_sha256') != digest(refs)):
            raise ValueError('Quality verification inputs/code/settings identity differs')
        state = read_json(run / 'state.json')
        identity = read_json(run / 'model_provenance.json')
        self._check(state, request, refs, run, settings, identity)
        report = self._verified(run, request, state, refs, settings, identity)
        self._unchanged(pins, roots, request['contract'])
        return {'status': 'passed', 'audit_status': report['status'], 'selected_rows': len(refs), 'model_calls': report['model_usage'].get('model_calls', 0), 'new_model_calls': 0, 'training_eligible': False, 'qualified_training_rows': 0, 'purpose': 'development_quality_audit'}
