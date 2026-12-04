"""汇总四臂消融结果：分离 repair 与 stop_override 的贡献。"""
import json
import collections
from pathlib import Path

rows = [json.loads(x) for x in
        Path('runs/ablation_repair_vs_stop.jsonl').read_text(encoding='utf-8').splitlines()]

print(f'episodes: {len(rows)}  config_hash: {len({r["config_hash"] for r in rows})}')
print()
agg = collections.defaultdict(lambda: {'n': 0, 'ok': 0, 'calls': 0, 'repair': 0, 'blocked': 0,
                                       'inv': 0, 'leak': 0})
for r in rows:
    a = agg[r['arm']]
    a['n'] += 1
    a['ok'] += int(r['success'])
    a['calls'] += r['calls']
    a['inv'] += r['invalid']
    a['repair'] += sum(1 for t in r['trace'] if t.startswith(('repair:', 'guard:', 'guard_')))
    a['blocked'] += sum(1 for t in r['trace'] if t in ('stop_blocked', 'guard_stop_blocked'))

print(f'{"arm":20s} {"success":>8s} {"calls":>6s} {"invalid":>8s}')
for arm in ('repair_only', 'stop_override_only', 'full'):
    a = agg[arm]
    print(f'{arm:20s} {a["ok"]}/{a["n"]:<6d} {a["calls"]:>6d} {a["inv"]:>8d}')

print('\n按族：')
by = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
for r in rows:
    c = by[r['family']][r['arm']]
    c[1] += 1
    c[0] += int(r['success'])
for fam in sorted(by):
    parts = [f'{arm}={by[fam][arm][0]}/{by[fam][arm][1]}' for arm in
             ('repair_only', 'stop_override_only', 'full')]
    print(f'  {fam:14s} ' + '  '.join(parts))
