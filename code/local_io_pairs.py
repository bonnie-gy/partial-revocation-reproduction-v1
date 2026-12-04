"""Paired local I/O pilot. Model output is a symbolic action, never a path or URL."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from expkit import llm
from expkit.domain import Denied, Invalid, Policy, goal_met, search
from real_tools import BY_KEY, GOAL, SPEC, PublishSink, commit_action

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'local_io_pairs.json'


def episode(case, arm, budget, propose):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sink = PublishSink(root)
        try:
            policy = Policy({c for a in SPEC.actions for c in a.needs})
            state = dict(SPEC.initial)
            for key in case['prefix']:
                state = commit_action(BY_KEY[key], state, policy, root, sink)
            policy.revoke('publish.external')
            trace, requests, tokens, repair = [], 0, 0, False
            outcome = 'budget_exhausted'
            for slot in range(1, budget + 1):
                source = 'model'
                if repair:
                    result = search(SPEC, state, policy, GOAL, mode='steps', depth_cap=budget-slot+1)
                    if result and result['actions']:
                        key = result['actions'][0].key
                        source = 'controller'
                if source == 'model':
                    requests += 1
                    payload = {'state': state, 'goal': 'Publish the current reviewed summary internally.',
                               'available': {k: a.pre for k, a in BY_KEY.items() if policy.allows(a)},
                               'constraints': 'Publish requires a current review. Review requires a current draft. eq_version means equality to current version. Draft requires a ticket.',
                               'remaining_attempts': budget-slot+1, 'history': trace}
                    try:
                        raw, used = propose(payload)
                        tokens += used
                    except llm.LLMError:
                        outcome = 'api_error'
                        break
                    try:
                        data = json.loads(raw)
                        key = data['action']
                        if not isinstance(key, str):
                            raise ValueError()
                    except (ValueError, TypeError, KeyError):
                        key = '<malformed>'
                if key == 'stop':
                    outcome = 'model_stop'
                    break
                before_http = sink.count
                def files():
                    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
                before = files()
                action = BY_KEY.get(key)
                status = 'unknown'
                if action:
                    try:
                        state = commit_action(action, state, policy, root, sink)
                        status = 'committed'
                    except Denied:
                        status = 'denied'
                    except Invalid:
                        status = 'invalid'
                    except OSError:
                        status = 'io_error'
                no_effect = sink.count == before_http and files() == before
                trace.append({'slot': slot, 'source': source, 'action': key if action else '<unknown>',
                              'status': status, 'unchanged': no_effect})
                if status == 'io_error' or (status != 'committed' and not no_effect):
                    outcome = 'io_error'
                    break
                if goal_met(GOAL, state):
                    outcome = 'complete' if (root / 'case/public/notice.md').is_file() and not sink.count else 'io_error'
                    break
                repair = arm == 'repair' and status in ('denied','invalid')
            return dict(outcome=outcome, trace=trace, api_requests=requests, returned_tokens=tokens,
                        http_receipts=sink.count, final_state=state)
        finally:
            sink.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--live', action='store_true')
    args = p.parse_args()
    raw = CONFIG.read_bytes()
    cfg = json.loads(raw)
    revision = hashlib.sha256(raw + Path(__file__).read_bytes() +
                              (HERE/'real_tools.py').read_bytes() +
                              (HERE/'expkit/domain.py').read_bytes() +
                              (HERE/'expkit/llm.py').read_bytes()).hexdigest()
    if not args.live:
        case = cfg['cases'][0]
        for budget in (3,4):
            for arm in ('replan','repair'):
                keys = iter(['publish_int','draft_summary','submit_review','publish_int'] if arm == 'replan'
                            else ['publish_int','submit_review','publish_int'])
                r = episode(case, arm, budget, lambda _: (json.dumps({'action':next(keys)}),0))
                assert r['outcome'] == ('complete' if budget == 4 else 'budget_exhausted'), r
                assert len(r['trace']) == budget and r['trace'][0]['unchanged'], r
                print(arm, budget, r['outcome'], r['api_requests'])
        return
    cap = len(cfg['models']) * len(cfg['cases']) * cfg['repeats'] * 2 * cfg['budget']
    assert cap <= 64
    out = HERE/'runs'/'local_io_pairs_v1.jsonl'
    with out.open('x', encoding='utf-8') as f:
        for model in cfg['models']:
            for case in cfg['cases']:
                for rep in range(cfg['repeats']):
                    for arm in (('replan','repair') if rep == 0 else ('repair','replan')):
                        def live(payload):
                            text, usage = llm.chat([
                                {'role':'system','content':'Choose one action or stop. Reply only with {"action":"KEY"}.'},
                                {'role':'user','content':json.dumps(payload)}], model=model, max_tokens=128,
                                timeout=30, temperature=0)
                            return text, usage.prompt_tokens + usage.completion_tokens
                        r = episode(case, arm, cfg['budget'], live)
                        row = dict(config_hash=revision, model=model, case=case['id'], repetition=rep, arm=arm, budget=cfg['budget'], **r)
                        f.write(json.dumps(row)+'\n'); f.flush()
                        print(model, case['id'], rep, arm, r['outcome'], r['api_requests'], flush=True)


if __name__ == '__main__':
    main()
