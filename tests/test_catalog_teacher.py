import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_catalog_qa as pipeline
import catalog_teacher as routing
from project_utils import read, write


def setup(tmp_path, monkeypatch, ids):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(pipeline, 'finalize', lambda *a, **kw: None)
    monkeypatch.setattr(routing, 'key', lambda cfg: 'fake-' + cfg['provider'])
    cfg = {'generation_root': 'generation', 'seed': 7}
    out = tmp_path / 'generation'; out.mkdir()
    provider = {'provider': 'honglin', 'endpoint': 'https://primary.invalid', 'model': 'mock',
                'max_completion_tokens': 1000, 'workers': 3, 'timeout_seconds': 1,
                'requests_per_minute': None}
    provider['fallback'] = dict(provider, provider='jd', endpoint='https://fallback.invalid',
                                workers=1, requests_per_minute=30)
    jobs = [{'sample_id': sid, 'expected': {'class': 'QSO', 'redshift': 1.2}, 'measurement_ids': {},
             'row': {'sample_id': sid, 'input_modality': 'catalog_only', 'image': None,
                     'messages': [{'role': 'user', 'content': sid}], 'provenance': {}},
             'request': {'messages': [{'role': 'user', 'content': sid}]}} for sid in ids]
    write(out / 'requests.json', jobs)
    return cfg, provider, jobs


class Response:
    def __init__(self, answer, code=200):
        self.status_code = code
        self.body = {'choices': [{'finish_reason': 'stop', 'message': {'content': answer}}]}
        self.text = json.dumps(self.body)

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(f'HTTP {self.status_code}')

    def json(self):
        return self.body


def test_primary_fallback_legacy_failures_resume_and_raw_preservation(tmp_path, monkeypatch):
    cfg, api, jobs = setup(tmp_path, monkeypatch, ['good', 'schema', 'rate_limit', 'bad', 'legacy'])
    out = tmp_path / 'generation'
    case = out / 'cases' / routing.hashlib.sha256(b'legacy').hexdigest()[:20]
    write(case / 'failed.json', {'job_sha256': pipeline.stable(jobs[-1]), 'policy': 'old JD-only failure'})
    calls = []
    valid = json.dumps({'class': 'QSO', 'redshift': 1.2, 'evidence': [],
                        'reason': 'The colors support a QSO interpretation, with remaining uncertainty.'}, indent=2)

    def post(endpoint, headers, json=None, timeout=None):
        sid = json['messages'][0]['content']; calls.append((endpoint, sid))
        if sid == 'bad':
            return Response('bad JSON')
        if endpoint == api['endpoint'] and sid == 'schema':
            return Response('{}')
        if endpoint == api['endpoint'] and sid == 'rate_limit':
            return Response('', 429)
        return Response(valid)

    monkeypatch.setattr(routing.requests, 'post', post)
    routing.run(cfg, api, pipeline)
    report = read(out / 'teacher_report.json')
    assert report['accepted'] == 4 and report['failed'] == 1 and report['complete']
    assert report['calls_this_run'] == {'honglin': 4, 'jd': 4}
    assert (api['endpoint'], 'legacy') not in calls
    for path in (out / 'cases').glob('*/accepted.json'):
        row = read(path)
        assert row['messages'][-1]['content'] == valid
        raw = read(tmp_path / row['provenance']['raw_response'])
        assert raw['response']['choices'][0]['message']['content'] == valid
    previous = list(calls)
    routing.run(cfg, api, pipeline)
    assert calls == previous, 'Accepted/exhausted requests must not be called again'


def test_jd_authorization_failure_is_pending_and_original_response_retained(tmp_path, monkeypatch):
    cfg, api, _ = setup(tmp_path, monkeypatch, ['blocked'])
    def post(endpoint, **kwargs):
        return Response('', 429 if endpoint == api['endpoint'] else 402)
    monkeypatch.setattr(routing.requests, 'post', post)
    with pytest.raises(RuntimeError, match='JD fallback unavailable'):
        routing.run(cfg, api, pipeline)
    out = tmp_path / 'generation'
    report = read(out / 'teacher_report.json')
    assert report['pending'] == 1 and not report['complete']
    assert not list((out / 'cases').glob('*/failed.json'))
    audit = read(next((out / 'cases').glob('*/attempt_jd_fallback.json')))
    assert audit['service_blocked'] and audit['status_code'] == 402
