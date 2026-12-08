"""Resumable, bounded Horizon-only requests; no cross-provider fallback."""
import base64
import copy
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import threading
import time

import requests

from project_utils import ROOT, read, write, sha
from generate_qa import key
from .common import CFG, GEN, stable, status
from .qa import strict_json


class ServiceUnavailable(RuntimeError):
    pass


class HorizonTeacher:
    def __init__(self):
        self.config = read(ROOT / CFG['teacher_config'])
        assert not self.config.get('fallback'), 'Horizon only; fallback forbidden'
        assert self.config['max_attempts'] == 2
        self.secret = key(self.config)
        self.local = threading.local()
        self.blocked = threading.Event()

    def session(self):
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.trust_env = self.config.get('trust_env', False)
        return self.local.session

    def payload(self, messages):
        result = {'model': self.config['model'], 'messages': copy.deepcopy(messages),
                  'stream': False, 'reasoning_effort': self.config['reasoning_effort'],
                  'max_completion_tokens': self.config['max_completion_tokens']}
        for message in result['messages']:
            if not isinstance(message['content'], list):
                continue
            for block in message['content']:
                if block.get('type') == 'image_url' and 'path' in block['image_url']:
                    spec = block['image_url']; path = ROOT / spec['path']
                    assert sha(path) == spec['sha256']
                    block['image_url'] = {'url': 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()}
        return result

    def request(self, job_id, messages, validator):
        folder = GEN / 'qa/calls' / stable(job_id)[:24]
        fingerprint = stable(messages)
        accepted = folder / 'accepted.json'
        if accepted.exists():
            audit = read(accepted)
            assert audit['request_sha256'] == fingerprint
            validator(audit['content'])
            return audit
        request = {'job_id': job_id, 'messages': messages, 'request_sha256': fingerprint}
        if (folder / 'request.json').exists():
            assert read(folder / 'request.json') == request
        else:
            write(folder / 'request.json', request)
        for attempt in range(1, 3):
            path = folder / f'attempt_{attempt}.json'
            if path.exists():
                audit = read(path)
                assert audit['request_sha256'] == fingerprint
                # A started call counts even if the previous process died before
                # retaining a response. Never exceed two paid attempts on resume.
                if audit.get('accepted'):
                    validator(audit['content']); write(accepted, audit); return audit
                continue
            if self.blocked.is_set():
                raise ServiceUnavailable('Horizon balance/authentication unavailable; unstarted jobs remain pending')
            if attempt == 2:
                time.sleep(self.config.get('retry_delay_seconds', 3))
                if self.blocked.is_set():
                    raise ServiceUnavailable('Horizon unavailable; retry remains pending')
            audit = {'job_id': job_id, 'request_sha256': fingerprint, 'attempt': attempt,
                     'started_unix': time.time(), 'provider': 'horizon', 'model': self.config['model'],
                     'accepted': False}
            write(path, audit)
            try:
                response = self.session().post(self.config['endpoint'],
                    headers={'Authorization': 'Bearer ' + self.secret,
                             'User-Agent': self.config.get('user_agent', 'OpenAI/Python')},
                    json=self.payload(messages), timeout=(20, self.config['timeout_seconds']))
                audit['status_code'] = response.status_code
                # Persist response content without allowing a proxy to echo the key.
                text = response.text.replace(self.secret, '[REDACTED]')
                if response.status_code in (401, 402, 403):
                    audit['service_blocked'] = True
                    self.blocked.set()
                if response.ok:
                    body = strict_json(text); audit['response'] = body
                else:
                    audit['http_error_body'] = text[:20000]
                response.raise_for_status()
                choice = body['choices'][0]
                assert choice.get('finish_reason') != 'length', 'Truncated teacher answer'
                obj = strict_json(choice['message']['content'])
                validator(obj)
                audit.update(content=obj, accepted=True, finished_unix=time.time())
                write(path, audit); write(accepted, audit)
                return audit
            except Exception as exc:
                audit.update(error=str(exc).replace(self.secret, '[REDACTED]'), finished_unix=time.time())
                write(path, audit)
                if audit.get('service_blocked'):
                    raise ServiceUnavailable('Horizon returned authentication/balance error; pending queue retained') from None
        write(folder / 'failed.json', {'job_id': job_id, 'attempts': 2,
              'policy': 'discard after one retry on Horizon; no JD; no direct-answer fallback'})
        return None

    def batch(self, jobs, label):
        """Continuously refill individual worker slots; bound queued requests."""
        results = {}; pending = iter(jobs); workers = self.config['workers']
        start = time.time(); last = 0
        with ThreadPoolExecutor(workers) as pool:
            futures = {}
            def refill():
                while len(futures) < workers and not self.blocked.is_set():
                    job = next(pending, None)
                    if job is None: break
                    futures[pool.submit(self.request, *job)] = job
            refill()
            blocked = False
            while futures:
                done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    job = futures.pop(future)
                    try: results[job[0]] = future.result()
                    except ServiceUnavailable: blocked = True
                if not blocked: refill()
                now = time.time()
                if now-last >= 10 or not futures:
                    status(label, finished=len(results), total=len(jobs), workers=workers,
                           active=len(futures), accepted=sum(isinstance(a, dict) for a in results.values()),
                           failed=sum(a is None for a in results.values()), blocked=blocked,
                           seconds=round(now-start, 1))
                    last = now
        if blocked: raise ServiceUnavailable('Horizon unavailable; resume the same command after account recovery')
        assert len(results) == len(jobs)
        return results
