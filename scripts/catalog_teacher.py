"""Independent primary/fallback queues for immutable catalog teacher requests."""
import base64
import copy
import fcntl
import hashlib
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

import requests

from generate_qa import key, Limiter
from project_utils import read, write, sha


def run(cfg, api, pipeline):
    root = pipeline.ROOT
    out = root / cfg['generation_root']
    lock = (out / '.teacher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    providers = [api, api['fallback']]
    secrets = [key(p) for p in providers]
    limiters = [Limiter(p['requests_per_minute']) if p.get('requests_per_minute') else None for p in providers]
    # Restarting the worker must not reset the JD rolling one-minute budget.
    now, monotonic_now = time.time(), time.monotonic()
    recent = [set(), set()]
    for path in (out / 'cases').glob('*/attempt*.json'):
        audit = read(path)
        started = audit.get('started_unix', 0)
        if 0 <= now - started < 60:
            for index, provider in enumerate(providers):
                if audit.get('provider', 'jd') == provider['provider']:
                    recent[index].add((audit.get('job_sha256'), started))
    for index, limiter in enumerate(limiters):
        if limiter:
            limiter.starts.extend(monotonic_now - (now - started)
                                  for _, started in sorted(recent[index], key=lambda x: x[1]))
    blocked = [threading.Event(), threading.Event()]
    route_hash = pipeline.stable([{k: p[k] for k in ('provider', 'endpoint', 'model')} for p in providers])
    write(out / 'active_teacher_config.json', api)  # Names and endpoints only; no key values.
    jobs = read(out / 'requests.json')
    random.Random(cfg['seed']).shuffle(jobs)
    counts = Counter()
    request_counts = Counter()
    count_lock = threading.Lock()

    def case_for(job):
        return out / 'cases' / hashlib.sha256(job['sample_id'].encode()).hexdigest()[:20]

    def accept(job, audit, path):
        assert audit['job_sha256'] == pipeline.stable(job), 'Request hash mismatch'
        body = audit['response']
        assert body['choices'][0].get('finish_reason') != 'length', 'Truncated teacher answer'
        raw = body['choices'][0]['message']['content']
        pipeline.validate_teacher(json.loads(raw), job)
        row = copy.deepcopy(job['row'])
        row['messages'].append({'role': 'assistant', 'content': raw})
        row['provenance'].update(
            teacher_job_sha256=audit['job_sha256'], raw_response=str(path.relative_to(root)),
            teacher_model=audit.get('model', api['model']), teacher_provider=audit.get('provider', 'jd'),
            validation='Schema, trusted targets, evidence references and modality constraints; not independent scientific certification')
        write(case_for(job) / 'accepted.json', row)
        failed = case_for(job) / 'failed.json'
        if failed.exists():
            failed.rename(failed.with_name(f'superseded_failure_{time.time_ns()}.json'))

    def initial_route(job):
        case = case_for(job)
        if (case / 'accepted.json').exists():
            r = read(case / 'accepted.json')
            assert r['provenance']['teacher_job_sha256'] == pipeline.stable(job)
            pipeline.validate_teacher(json.loads(r['messages'][-1]['content']), job)
            return 'accepted'
        if (case / 'failed.json').exists():
            failure = read(case / 'failed.json')
            assert failure['job_sha256'] == pipeline.stable(job)
            if failure.get('route_hash') == route_hash:
                return 'failed'
        # Recover a response committed just before interruption, without another API call.
        attempts = sorted(case.glob('attempt*.json'))
        for path in attempts:
            old = read(path)
            assert old['job_sha256'] == pipeline.stable(job)
            if old.get('accepted'):
                accept(job, old, path)
                return 'accepted'
        # Older JD-only failures also receive the explicitly requested JD regeneration.
        return 1 if attempts or (case / 'failed.json').exists() else 0

    def request_once(job, index):
        provider = providers[index]
        case = case_for(job)
        path = case / ('attempt_honglin.json' if index == 0 else 'attempt_jd_fallback.json')
        if path.exists():
            previous = read(path)
            assert previous['job_sha256'] == pipeline.stable(job)
            if previous.get('accepted'):
                accept(job, previous, path)
                return 'accepted'
            if not previous.get('service_blocked'):
                return 'fallback' if index == 0 else 'failed'
            # A fresh invocation may resume after an external service/account repair.
            path.rename(path.with_name(f'{path.stem}_blocked_{time.time_ns()}.json'))
        if blocked[index].is_set():
            return 'fallback' if index == 0 else 'pending'
        write(case / 'input.json', job)
        payload = copy.deepcopy(job['request'])
        payload.update(model=provider['model'], stream=False, max_completion_tokens=provider['max_completion_tokens'])
        for message in payload['messages']:
            if not isinstance(message['content'], list):
                continue
            for block in message['content']:
                if block['type'] == 'image_url':
                    p = root / job['row']['image']
                    assert sha(p) == block['image_url']['sha256']
                    block['image_url'] = {'url': 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()}
        if limiters[index]:
            limiters[index].wait()
        if blocked[index].is_set():
            return 'fallback' if index == 0 else 'pending'
        audit = {'started_unix': time.time(), 'job_sha256': pipeline.stable(job), 'accepted': False,
                 'provider': provider['provider'], 'endpoint': provider['endpoint'], 'model': provider['model'],
                 'route_hash': route_hash, 'routing_attempt': index + 1}
        with count_lock:
            request_counts[provider['provider']] += 1
        write(path, audit)  # Persist the request start before network I/O, including interrupted calls.
        try:
            headers = {'Authorization': 'Bearer ' + secrets[index]}
            if provider.get('user_agent'):
                headers['User-Agent'] = provider['user_agent']
            response = requests.post(provider['endpoint'], headers=headers,
                                     json=payload, timeout=provider['timeout_seconds'])
            audit.update(status_code=response.status_code, response_text=response.text)
            if response.status_code in (401, 402, 403):
                audit['service_blocked'] = True
                blocked[index].set()
            response.raise_for_status()
            audit['response'] = response.json()
            body = audit['response']
            assert body['choices'][0].get('finish_reason') != 'length', 'Truncated teacher answer'
            pipeline.validate_teacher(json.loads(body['choices'][0]['message']['content']), job)
            audit.update(accepted=True, finished_unix=time.time())
            write(path, audit)
            accept(job, audit, path)
            return 'accepted'
        except Exception as exc:
            error = str(exc)
            for secret in secrets:
                error = error.replace(secret, '[REDACTED]')
            audit.update(error=error, finished_unix=time.time())
            write(path, audit)
            if index == 0:
                return 'fallback'
            return 'pending' if audit.get('service_blocked') else 'failed'

    def report():
        with count_lock:
            calls = dict(request_counts)
        pipeline.progress(cfg, 'teacher_generation', requested=len(jobs), finished=sum(counts.values()),
                          **dict(counts), primary_provider=api['provider'], primary_workers=api['workers'],
                          fallback_provider=providers[1]['provider'], fallback_workers=providers[1]['workers'],
                          fallback_requests_per_minute=providers[1]['requests_per_minute'],
                          calls_this_run=calls, primary_service_blocked=blocked[0].is_set(),
                          fallback_service_blocked=blocked[1].is_set())

    report()
    with ThreadPoolExecutor(max_workers=api['workers']) as main_pool, \
         ThreadPoolExecutor(max_workers=providers[1]['workers']) as fallback_pool:
        pools = [main_pool, fallback_pool]
        futures = {}
        for job in jobs:
            route = initial_route(job)
            if isinstance(route, str):
                counts[route] += 1
            else:
                futures[pools[route].submit(request_once, job, route)] = (job, route)
        report()
        last_export = sum(counts.values())
        while futures:
            done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                job, index = futures.pop(future)
                result = future.result()
                if result == 'fallback':
                    futures[fallback_pool.submit(request_once, job, 1)] = (job, 1)
                    continue
                if result == 'failed':
                    write(case_for(job) / 'failed.json', {'sample_id': job['sample_id'],
                          'job_sha256': pipeline.stable(job), 'route_hash': route_hash,
                          'policy': 'One primary attempt and one JD fallback; discard after fallback failure'})
                counts[result] += 1
            if not done or sum(counts.values()) % 10 == 0 or not futures:
                report()
            if sum(counts.values()) - last_export >= 200:
                pipeline.finalize(cfg, pending=True)
                last_export = sum(counts.values())
    write(out / 'teacher_report.json', {'requested': len(jobs), **dict(counts),
          'complete': not counts['pending'], 'calls_this_run': dict(request_counts), 'route_hash': route_hash})
    if counts['pending']:
        pipeline.finalize(cfg, pending=True)
        pipeline.progress(cfg, 'blocked_by_teacher_service', **dict(counts))
        raise RuntimeError('JD fallback unavailable; pending requests retained for resumption')
