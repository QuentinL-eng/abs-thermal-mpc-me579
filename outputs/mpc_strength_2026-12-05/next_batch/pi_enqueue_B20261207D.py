#!/usr/bin/env python3
"""Continuous Print enqueue for batch B20261207D. Copy to the Pi as ~/overnight/enqueue_B20261207D.py.
Same API calls as ~/overnight/enqueue.py (last batch), plus draft promotion (/job/edit draft=false).

  python3 enqueue_B20261207D.py --dry              # print the order only
  python3 enqueue_B20261207D.py --only 1           # coupon 1 only (first-article print)
  python3 enqueue_B20261207D.py --from 2           # coupons 2..22 after the first article passed
Order = print_order in batch_manifest.csv. Files must already be byte-exact in ~/.octoprint/uploads/.
"""
import json, re, sys, urllib.request, urllib.parse

ORDER = ["B20261207D_T230", "B20261207D_T231", "B20261207D_T232", "B20261207D_T233", "B20261207D_T234",
         "B20261207D_T235", "B20261207D_T236", "B20261207D_T237", "B20261207D_T238", "B20261207D_T239",
         "B20261207D_T240", "B20261207D_T241", "B20261207D_T242", "B20261207D_T243", "B20261207D_T244",
         "B20261207D_T245", "B20261207D_T246", "B20261207D_T247", "B20261207D_T248", "B20261207D_T249",
         "B20261207D_T253", "B20261207D_T254"]
key = re.search(r"^\s*key:\s*(\S+)", open('/home/cimpi/.octoprint/config.yaml').read(), re.M).group(1)
B = 'http://127.0.0.1:5000'


def post(path, form):
    req = urllib.request.Request(B + path, data=urllib.parse.urlencode(form).encode(), headers={'X-Api-Key': key})
    return json.loads(urllib.request.urlopen(req, timeout=20).read() or b'{}')


args = sys.argv[1:]
lo, hi = 1, len(ORDER)
if '--only' in args: lo = hi = int(args[args.index('--only') + 1])
if '--from' in args: lo = int(args[args.index('--from') + 1])
for n in range(lo, hi + 1):
    sid = ORDER[n - 1]
    if '--dry' in args:
        print(n, sid); continue
    j = post('/plugin/continuousprint/job/add', {'json': json.dumps({'name': sid})})
    s = post('/plugin/continuousprint/set/add', {'json': json.dumps({'job': j['id'], 'path': sid + '.gcode', 'sd': False, 'count': 1})})
    e = post('/plugin/continuousprint/job/edit', {'json': json.dumps({'queue': 'local', 'id': j['id'], 'draft': False})})
    print(n, sid, 'job', j['id'], 'set ok' if s else s, 'draft' if e.get('draft', False) else 'promoted', flush=True)
