#!/usr/bin/env python3
"""DoE operator panel: a small local web page for running this PC's DoE runs.

    python3 ~/gpuFV/calib/doe/ops/panel.py [--open] [--port 8650]

Windows: double-click DoE_panel.cmd (same folder), which runs this and opens the page.
The page only listens on 127.0.0.1. Every button runs the same scripts as README_OPERATOR.md
(setup.sh, start.sh, stop.sh, status.sh, pack.sh); the panel adds the choice of this PC's runs,
which it writes to assign/<hostname>.txt. Python standard library only.
"""
import argparse, csv, glob, json, os, re, secrets, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OPS = os.path.dirname(os.path.realpath(__file__))
ID_RE = re.compile(r'^S1[A-Z]-\d{2}$')
TOKEN = secrets.token_hex(16)


def load_cfg():
    keys = 'HOST DOE ASSIGN CSV SRC RUNS LOG STOPF ROOT MIN_FREE_GB'.split()
    script = 'source "$1/common.sh"; printf "%s\\n" ' + ' '.join(f'"${k}"' for k in keys)
    out = subprocess.run(['bash', '-c', script, '_', OPS], capture_output=True, text=True, check=True)
    return dict(zip(keys, out.stdout.splitlines()))


C = load_cfg()
ASSIGN_DIR = os.path.join(C['DOE'], 'assign')
PACKS = os.path.join(C['DOE'], 'packs')


# ---------------------------------------------------------------- data
def read_runs():
    """runs_stage1X.csv rows, in file order, as short display records."""
    rows = []
    with open(C['CSV'], newline='') as f:
        for r in csv.DictReader(f):
            rid = (r.get('run_id') or '').strip()
            if not ID_RE.match(rid):
                continue
            def num(k):
                try:
                    return float((r.get(k) or '').strip())
                except ValueError:
                    return None
            q, v = num('HS_Q_W'), num('HS_velocity_m_s')
            rows.append(dict(
                id=rid,
                power=f'{q / 1000:g} kW' if q else '',
                speed=f'{v * 60:.3g} m/min' if v else '',
                pair='CR3/DP' if 'DP' in (r.get('plates') or '') else 'CR3/CR3',
                gap=num('gap_mm'), step=num('step_mm'), angle=num('plate_angle_deg'),
                note=(r.get('mesh') or '').strip()))
    return rows


def parse_assign(path):
    """(comment header lines, ids in order) of one assign file."""
    head, ids = [], []
    if not os.path.exists(path):
        return head, ids
    with open(path) as f:
        for line in f:
            s = line.split('#', 1)[0].strip()
            if s:
                ids.append(s)
            elif not ids:
                head.append(line.rstrip('\n'))
    return head, ids


def all_assign():
    """{host: [ids]} for every assign/*.txt."""
    out = {}
    for p in sorted(glob.glob(os.path.join(ASSIGN_DIR, '*.txt'))):
        out[os.path.basename(p)[:-4]] = parse_assign(p)[1]
    return out


def write_assign(path, head, ids):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        for h in head:
            f.write(h + '\n')
        for i in ids:
            f.write(i + '\n')
    os.replace(tmp, path)


def case_dir(rid):
    d = sorted(glob.glob(os.path.join(C['RUNS'], f'doe_{rid}_P*')))
    return d[0] if d else None


def latest_time(c):
    ts = []
    for n in os.listdir(c):
        try:
            if os.path.isdir(os.path.join(c, n)):
                ts.append(float(n))
        except ValueError:
            pass
    return max(ts) if ts else None


def case_state(rid):
    """new | partial | finished (same rule as common.sh), plus latest time."""
    c = case_dir(rid)
    if not c or not os.path.exists(os.path.join(c, 'doe_case.json')):
        return 'new', None, c
    try:
        end = float(json.load(open(os.path.join(c, 'doe_case.json')))['endTime'])
    except Exception:
        end = None
    t = latest_time(c)
    if end is not None and t is not None and t >= end * (1 - 1e-9):
        return 'finished', t, c
    return 'partial', t, c


def last_ends():
    """Last 'end <ID> rc ...' line per ID from this PC's chain log."""
    out = {}
    try:
        with open(C['LOG'], errors='replace') as f:
            for line in f:
                m = re.search(r' end (\S+) rc (.*)$', line)
                if m:
                    out[m.group(1)] = 'rc ' + m.group(2).strip()
    except FileNotFoundError:
        pass
    return out


_status = {'at': 0, 'text': ''}
_status_lock = threading.Lock()


def status_text(max_age=15):
    """status.sh output without the GPU query (nvidia-smi only runs on the Check GPU button)."""
    with _status_lock:
        if time.time() - _status['at'] > max_age:
            env = dict(os.environ, DOE_NO_GPU='1')
            try:
                r = subprocess.run(['bash', os.path.join(OPS, 'status.sh')], capture_output=True,
                                   text=True, timeout=120, env=env)
                _status['text'] = r.stdout + r.stderr
            except subprocess.TimeoutExpired:
                _status['text'] = 'status.sh did not answer within 2 minutes'
            _status['at'] = time.time()
        return _status['text']


def git_branch():
    try:
        return subprocess.run(['git', '-C', C['ROOT'], 'rev-parse', '--abbrev-ref', 'HEAD'],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ''


def state():
    st = status_text()
    s = dict(host=C['HOST'], now=time.strftime('%d/%m %H:%M:%S'), status_text=st,
             running='Chain: RUNNING' in st, stopflag='STOP_CHAIN is set' in st,
             stall='POSSIBLE STALL' in st, min_free=int(C['MIN_FREE_GB']),
             setup_done=os.path.exists(os.path.join(C['SRC'], 'constant/polyMesh/owner')),
             branch=git_branch(), job=job_view())
    m = re.search(r'Current run: (\S+)\s+t = (\S+) of (\S+) s\s+\((\d+) %\)(?:\s+ETA ([\d.]+) h)?', st)
    s['current'] = dict(id=m.group(1), t=m.group(2), end=m.group(3), pct=int(m.group(4)),
                        eta=m.group(5)) if m else None
    m = re.search(r'Last log write: (\d+) min ago', st)
    s['age'] = int(m.group(1)) if m else None
    m = re.search(r'Free disk: (\d+) GB', st)
    s['free_gb'] = int(m.group(1)) if m else None

    assign = all_assign()
    mine = assign.get(C['HOST'], [])
    owner = {}
    for h, ids in assign.items():
        for i in ids:
            owner.setdefault(i, []).append(h)
    ends = last_ends()
    runs = []
    for r in read_runs():
        here, t, c = case_state(r['id'])
        packed = bool(c) and any(os.path.exists(os.path.join(PACKS, os.path.basename(c) + suf))
                                 for suf in ('_final.tar', '_all.tar'))
        runs.append(dict(r, owners=owner.get(r['id'], []), here=here,
                         t=t, last=ends.get(r['id'], ''), packed=packed))
    s.update(queue=mine, runs=runs, others=sorted(h for h in assign if h != C['HOST']))
    s['hints'] = hints(s)
    return s


def hints(s):
    h = []
    byid = {r['id']: r for r in s['runs']}
    q = [byid[i] for i in s['queue'] if i in byid]
    left = [r for r in q if r['here'] != 'finished']
    if not s['setup_done']:
        h.append(('act', 'First time on this PC: press "Set up this PC" and wait for SETUP OK (about 5 minutes).'))
    if not s['queue']:
        h.append(('act', 'No runs are chosen for this PC yet. Tick runs under "All runs", then press "Save queue".'))
    if s['stall']:
        h.append(('bad', 'Possible stall: no log write for 30 min or more. Press "Stop now", wait 5 minutes, then "Start". '
                         'If it stalls again at the same point, stop it and tell the project owner.'))
    elif s['running']:
        msg = 'Running normally.'
        if s['stopflag']:
            msg += ' It stops when the current run ends ("Stop after this run" was pressed).'
        h.append(('ok', msg))
    elif left and s['setup_done']:
        h.append(('act', f'The runs are not running and {len(left)} on this PC are not finished. Press "Start".'))
    elif q and not left:
        h.append(('ok', 'All runs on this PC are finished. Pack them and hand them back.'))
    for r in q:
        if 'FAILED' in r['last'] or 'build-failed' in r['last']:
            h.append(('bad', f'{r["id"]} failed ({r["last"]}). Tell the project owner; press "Show log" for the last lines. Don\'t delete anything.'))
    if s['free_gb'] is not None and s['free_gb'] < 100:
        h.append(('bad', f'Only {s["free_gb"]} GB free. Pack finished runs and copy them off; the runs stop below {s["min_free"]} GB. '
                         'Ask the project owner before deleting anything.'))
    unpacked = [r['id'] for r in q if r['here'] == 'finished' and not r['packed']]
    if unpacked:
        h.append(('act', f'{len(unpacked)} finished run(s) not packed yet: {", ".join(unpacked)}.'))
    return [dict(level=a, text=b) for a, b in h]


# ---------------------------------------------------------------- jobs
_job = {'name': '', 'out': [], 'rc': None, 'running': False, 'at': ''}
_job_lock = threading.Lock()


def job_view():
    with _job_lock:
        return dict(name=_job['name'], out=''.join(_job['out'])[-60000:], rc=_job['rc'],
                    running=_job['running'], at=_job['at'])


def start_job(name, argv, env=None):
    with _job_lock:
        if _job['running']:
            return False
        _job.update(name=name, out=[], rc=None, running=True, at=time.strftime('%d/%m %H:%M'))

    def work():
        try:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, env=env, stdin=subprocess.DEVNULL)
            for line in p.stdout:
                with _job_lock:
                    _job['out'].append(line)
            rc = p.wait()
        except Exception as e:
            with _job_lock:
                _job['out'].append(f'panel error: {e}\n')
            rc = -1
        with _job_lock:
            _job.update(rc=rc, running=False)
        _status['at'] = 0      # refresh status after any action
    threading.Thread(target=work, daemon=True).start()
    return True


def sh(script, *args):
    return ['bash', os.path.join(OPS, script), *args]


def action(a, rid=None):
    s_run = 'Chain: RUNNING' in status_text(max_age=0)
    if a == 'setup':
        if s_run:
            return 'The runs are going: setup is not needed now (stop them first if the owner asks for it).'
        return start_job('Set up this PC', sh('setup.sh')) or 'busy'
    if a == 'start':
        return start_job('Start', sh('start.sh')) or 'busy'
    if a == 'stop_after':
        return start_job('Stop after this run', sh('stop.sh', 'after-this-run')) or 'busy'
    if a == 'stop_now':
        return start_job('Stop now', sh('stop.sh', 'now')) or 'busy'
    if a == 'gpu':
        return start_job('Status with GPU check', sh('status.sh')) or 'busy'
    if a == 'log':
        return start_job('Last 60 log lines', ['tail', '-n', '60', C['LOG']]) or 'busy'
    if a == 'update':
        cmd = ('cd "$1" && b="$(git rev-parse --abbrev-ref HEAD)" && echo "branch $b" && '
               'if [ "$b" != transfer/sn400531 ]; then echo "FAIL: expected branch transfer/sn400531; ask the project owner"; exit 1; fi && '
               'git pull --ff-only && echo "UPDATED (lists and scripts). A change of order takes effect after the current run."')
        return start_job('Get latest scripts and lists', ['bash', '-c', cmd, '_', C['ROOT']]) or 'busy'
    if a in ('pack', 'pack_all'):
        if not rid or not ID_RE.match(rid):
            return 'bad run ID'
        args = [rid] + (['--all'] if a == 'pack_all' else [])
        return start_job(f'Pack {rid}' + (' (all time steps)' if a == 'pack_all' else ''), sh('pack.sh', *args)) or 'busy'
    if a == 'packs_folder':
        os.makedirs(PACKS, exist_ok=True)
        try:
            w = subprocess.run(['wslpath', '-w', PACKS], capture_output=True, text=True).stdout.strip()
            subprocess.Popen(['explorer.exe', w], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:
            return f'could not open Explorer ({e}). The folder is {PACKS}'
    return 'unknown action'


def save_queue(ids, takeover):
    """Write this PC's list. Runs on another PC's list need an explicit take-over, which removes
    them from that PC's list in this copy of the repository."""
    runs = {r['id'] for r in read_runs()}
    errs = []
    if len(set(ids)) != len(ids):
        errs.append('a run is listed twice')
    bad = [i for i in ids if i not in runs]
    if bad:
        errs.append('not in runs_stage1X.csv: ' + ', '.join(bad))
    assign = all_assign()
    mine_old = assign.get(C['HOST'], [])
    st = state_light()
    if st['current'] and st['current'] in mine_old and st['current'] not in ids:
        errs.append(f'{st["current"]} is running now and cannot be removed; stop it first')
    moved = []
    for h, other in assign.items():
        if h == C['HOST']:
            continue
        clash = [i for i in ids if i in other]
        need = [i for i in clash if i not in takeover]
        if need:
            errs.append(f'on {h}\'s list (take it over first): ' + ', '.join(need))
        moved += [(h, i) for i in clash if i in takeover]
    if errs:
        return dict(ok=False, error='; '.join(errs))
    for h in {h for h, _ in moved}:
        path = os.path.join(ASSIGN_DIR, h + '.txt')
        head, other = parse_assign(path)
        take = {i for hh, i in moved if hh == h}
        write_assign(path, head, [i for i in other if i not in take])
    path = C['ASSIGN']
    head, _ = parse_assign(path)
    if not head:
        head = [f'# Run IDs for {C["HOST"]}, one per line, in run order (written by the DoE panel).']
    write_assign(path, head, ids)
    _status['at'] = 0
    msg = f'Saved: {len(ids)} runs for {C["HOST"]}.'
    if moved:
        msg += (' Taken over: ' + ', '.join(f'{i} from {h}' for h, i in moved) +
                '. Tell the project owner now, so those PCs drop them too.')
    if st['running']:
        msg += ' The runs are going: the new list is used from the next run on.'
    return dict(ok=True, msg=msg)


def state_light():
    st = status_text(max_age=0)
    m = re.search(r'Current run: (\S+)', st)
    return dict(running='Chain: RUNNING' in st, current=m.group(1) if m else None)


# ---------------------------------------------------------------- web
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json'):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == '/':
            return self.send(200, PAGE.replace('__TOKEN__', TOKEN), 'text/html')
        if self.path == '/api/state':
            return self.send(200, json.dumps(state()))
        if self.path == '/api/job':
            return self.send(200, json.dumps(job_view()))
        self.send(404, '{}')

    def do_POST(self):
        if self.headers.get('X-Token') != TOKEN:
            return self.send(403, json.dumps(dict(ok=False, error='reload the page')))
        n = int(self.headers.get('Content-Length') or 0)
        try:
            d = json.loads(self.rfile.read(n) or b'{}')
        except ValueError:
            return self.send(400, json.dumps(dict(ok=False, error='bad request')))
        if self.path == '/api/action':
            r = action(d.get('action'), d.get('id'))
            ok = r is True
            return self.send(200, json.dumps(dict(ok=ok, error=None if ok else
                                                  ('another action is still going' if r == 'busy' else r))))
        if self.path == '/api/queue':
            ids = [str(i) for i in d.get('ids', [])]
            tk = [str(i) for i in d.get('takeover', [])]
            return self.send(200, json.dumps(save_queue(ids, tk)))
        self.send(404, '{}')


def open_browser(url):
    try:
        subprocess.Popen(['explorer.exe', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=int(os.environ.get('DOE_PANEL_PORT', 8650)))
    ap.add_argument('--open', action='store_true', help='open the page in the Windows browser')
    a = ap.parse_args()
    url = f'http://localhost:{a.port}/'
    try:
        srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    except OSError:
        print(f'The DoE panel is already open (or port {a.port} is taken): {url}')
        if a.open:
            open_browser(url)
        return
    print(f'DoE panel for {C["HOST"]}: {url}')
    print('Keep this window open while the runs go (minimised is fine). Ctrl+C closes the panel only.')
    if a.open:
        open_browser(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('Panel closed. The runs are not affected.')


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DoE runs</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#0f1218);--ink:light-dark(#111827,#e5e8ef);--mute:light-dark(#5b6472,#98a1b3);
--rule:light-dark(#dde2ea,#2a3140);--panel:light-dark(#f3f5f9,#171c26);--blue:light-dark(#1d4ed8,#7ea2ff);
--ok:light-dark(#137a3f,#4fc483);--bad:light-dark(#b42318,#ff8a78);--act:light-dark(#9a5b00,#f3b65c)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 20px 60px}
header{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 18px;border-bottom:3px solid var(--blue);padding-bottom:10px}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:26px 0 8px}
.chip{font-weight:600;padding:2px 10px;border-radius:999px;border:1px solid currentColor}
.chip.ok{color:var(--ok)}.chip.bad{color:var(--bad)}.chip.act{color:var(--act)}
.mute{color:var(--mute)}.small{font-size:13px}
.hints{list-style:none;padding:0;margin:14px 0 0}
.hints li{padding:8px 12px;border-left:4px solid;margin:0 0 6px;background:var(--panel)}
.hints .ok{border-color:var(--ok)}.hints .bad{border-color:var(--bad)}.hints .act{border-color:var(--act)}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
button{font:inherit;min-height:38px;padding:0 14px;border-radius:6px;border:1px solid var(--rule);background:var(--panel);color:var(--ink);cursor:pointer}
button.main{background:var(--blue);border-color:var(--blue);color:#fff;font-weight:600}
button.warn{border-color:var(--bad);color:var(--bad)}
button:disabled{opacity:.45;cursor:not-allowed}
button.s{min-height:28px;padding:0 8px;font-size:13px}
.cur{display:grid;grid-template-columns:auto 1fr;gap:4px 16px;margin-top:6px}
.bar{height:10px;background:var(--panel);border:1px solid var(--rule);border-radius:5px;overflow:hidden;margin:6px 0}
.bar i{display:block;height:100%;background:var(--blue)}
.cols{display:grid;grid-template-columns:minmax(0,1fr);gap:4px}
#qB td{white-space:nowrap}
table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;font-weight:600;border-bottom:2px solid var(--ink);padding:5px 8px 5px 0;white-space:nowrap}
td{border-bottom:1px solid var(--rule);padding:4px 8px 4px 0;vertical-align:middle}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
tr.other td{color:var(--mute)}
.scroll{max-height:420px;overflow:auto;border:1px solid var(--rule);border-radius:6px;padding:0 8px}
thead th{position:sticky;top:0;background:var(--bg)}
.st-finished{color:var(--ok);font-weight:600}.st-partial{color:var(--act);font-weight:600}.st-failed{color:var(--bad);font-weight:600}
pre{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:10px 12px;max-height:360px;overflow:auto;font-size:13px;white-space:pre-wrap;margin:0}
.save{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:10px}
.msg{margin-top:8px;font-weight:600}.msg.err{color:var(--bad)}.msg.okm{color:var(--ok)}
.filt{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px}
.filt input{font:inherit;min-height:32px;padding:0 8px;border:1px solid var(--rule);border-radius:6px;background:var(--bg);color:var(--ink)}
footer{margin-top:30px;font-size:13px;color:var(--mute)}
</style></head><body><main>
<header><h1>DoE runs on <span id="host"></span></h1><span id="chip" class="chip"></span><span class="mute small" id="upd"></span></header>
<ul class="hints" id="hints"></ul>

<div class="btns">
<button id="bSetup">Set up this PC</button>
<button id="bStart" class="main">Start</button>
<button id="bStopA">Stop after this run</button>
<button id="bStopN" class="warn">Stop now</button>
<button id="bUpd">Get latest scripts and lists</button>
<button id="bGpu">Check GPU</button>
<button id="bLog">Show log</button>
<button id="bPacks">Open packs folder</button>
</div>

<h2>Current run</h2>
<div id="cur" class="mute">No run is going.</div>

<div class="cols">
<section>
<h2>This PC's queue <span class="mute small">(runs in this order)</span></h2>
<div class="scroll"><table><thead><tr><th>#</th><th>Run</th><th>Settings</th><th>State here</th><th></th></tr></thead><tbody id="qB"></tbody></table></div>
<div class="save"><button id="bSave" class="main" disabled>Save queue</button><button id="bUndo" disabled>Undo changes</button><span id="dirty" class="mute small"></span></div>
<div id="msg" class="msg"></div>
</section>
<section>
<h2>All runs <span class="mute small">(tick to add to this PC)</span></h2>
<div class="filt"><input id="fTxt" placeholder="Filter, e.g. S1V or 2.5 kW" aria-label="Filter runs"><label><input type="checkbox" id="fFree"> only runs no PC has</label></div>
<div class="scroll"><table><thead><tr><th></th><th>Run</th><th>Power</th><th>Speed</th><th>Plates</th><th>PC</th><th>Note</th></tr></thead><tbody id="aB"></tbody></table></div>
</section>
</div>

<h2>Output <span class="mute small" id="jobN"></span></h2>
<pre id="out">Loading...</pre>

<footer>Keep the black "DoE panel" window open while the runs go (minimised is fine): closing every Ubuntu window can make Windows stop Ubuntu, and the runs with it. Disk free: <b id="disk"></b>. Branch: <span id="br"></span>.</footer>
</main>
<script>
const TOKEN='__TOKEN__';let S=null,Q=null,TK=new Set(),showJob=false;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function post(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json','X-Token':TOKEN},body:JSON.stringify(b)});return r.json()}
function runOf(id){return S.runs.find(r=>r.id===id)}
function hereTxt(r){if(!r)return'';if(S.current&&S.current.id===r.id)return'<span class="st-partial">running</span> <span class="mute small">t '+esc(S.current.t)+' s</span>';if(/FAILED|build-failed/.test(r.last))return'<span class="st-failed">failed</span>';
 if(r.here==='finished')return'<span class="st-finished">finished</span>'+(r.packed?' <span class="mute small">packed</span>':'');
 if(r.here==='partial')return'<span class="st-partial">started</span> <span class="mute small">t '+esc(r.t)+'</span>';return'<span class="mute">not started</span>'}
function sets(r){return r?esc([r.power,r.speed,r.pair].filter(Boolean).join(', ')):''}
function dirty(){return JSON.stringify(Q)!==JSON.stringify(S.queue)}
function renderQ(){const cur=S.current&&S.current.id;
 $('qB').innerHTML=Q.map((id,k)=>{const r=runOf(id);const fin=r&&r.here==='finished';
  return`<tr><td class="n">${k+1}</td><td class="n"><b>${esc(id)}</b></td><td>${sets(r)}</td><td>${hereTxt(r)}</td><td class="n">`+
  `<button class="s" data-up="${k}" ${k?'':'disabled'} aria-label="Move ${esc(id)} up">▲</button> <button class="s" data-dn="${k}" ${k<Q.length-1?'':'disabled'} aria-label="Move ${esc(id)} down">▼</button> `+
  `<button class="s" data-rm="${esc(id)}" ${id===cur?'disabled':''}>Remove</button>`+
  (r&&r.here!=='new'?` <button class="s" data-pk="${esc(id)}">Pack</button> <button class="s" data-pa="${esc(id)}">Pack all steps</button>`:'')+`</td></tr>`}).join('')||'<tr><td colspan="5" class="mute">No runs chosen yet.</td></tr>';
 const d=dirty();$('bSave').disabled=!d;$('bUndo').disabled=!d;$('dirty').textContent=d?'Not saved yet.':'';
 renderA()}
function renderA(){const f=$('fTxt').value.trim().toLowerCase(),free=$('fFree').checked;
 $('aB').innerHTML=S.runs.filter(r=>{const others=r.owners.filter(h=>h!==S.host);
   if(free&&(others.length||Q.includes(r.id)))return false;
   return!f||[r.id,r.power,r.speed,r.pair,r.note,...r.owners].join(' ').toLowerCase().includes(f)}).map(r=>{
  const inQ=Q.includes(r.id),others=r.owners.filter(h=>h!==S.host);
  const pc=inQ?'<b>this PC</b>':others.length?esc(others.join(', ')):'<span class="mute">none</span>';
  return`<tr class="${others.length&&!inQ?'other':''}"><td><input type="checkbox" data-ck="${esc(r.id)}" ${inQ?'checked':''} ${S.current&&S.current.id===r.id?'disabled':''} aria-label="${esc(r.id)} on this PC"></td>`+
  `<td class="n"><b>${esc(r.id)}</b></td><td class="n">${esc(r.power)}</td><td class="n">${esc(r.speed)}</td><td class="n">${esc(r.pair)}</td><td class="n">${pc}</td><td class="small">${esc(r.note)}</td></tr>`}).join('')}
function render(){
 $('host').textContent=S.host;$('upd').textContent='updated '+S.now;$('disk').textContent=(S.free_gb??'?')+' GB';$('br').textContent=S.branch||'?';
 const ch=$('chip');if(S.stall){ch.className='chip bad';ch.textContent='Possible stall'}else if(S.running){ch.className='chip ok';ch.textContent=S.stopflag?'Running, stops after this run':'Running'}else{ch.className='chip act';ch.textContent='Not running'}
 $('hints').innerHTML=S.hints.map(h=>`<li class="${h.level}">${esc(h.text)}</li>`).join('');
 const c=S.current;$('cur').innerHTML=c?`<div class="cur"><b>${esc(c.id)}</b><span>t = ${esc(c.t)} of ${esc(c.end)} s, ${c.pct} %${c.eta?', about '+esc(c.eta)+' h left':''}${S.age!=null?' · last log write '+S.age+' min ago':''}</span></div><div class="bar"><i style="width:${Math.min(100,c.pct)}%"></i></div>`:'<span class="mute">No run is going.</span>';
 const busy=S.job.running;
 $('bSetup').disabled=busy||S.running;$('bStart').disabled=busy||S.running||!S.setup_done||!S.queue.some(id=>{const r=runOf(id);return r&&r.here!=='finished'});
 $('bStopA').disabled=busy||!S.running||S.stopflag;$('bStopN').disabled=busy||!S.running;
 for(const b of['bUpd','bGpu','bLog'])$(b).disabled=busy;
 if(Q===null||!dirty())Q=[...S.queue];renderQ();renderJob(S.job)}
function renderJob(j){if(showJob&&j.name){$('jobN').textContent=j.name+' · '+(j.running?'running...':'finished, exit code '+j.rc);$('out').textContent=j.out||'(no output yet)';$('out').scrollTop=1e9}
 else{$('jobN').textContent='status';$('out').textContent=S.status_text}}
async function refresh(){try{S=await (await fetch('/api/state')).json();render()}catch(e){$('upd').textContent='panel not answering: is the DoE panel window still open?'}}
async function poll(){if(!S||!S.job.running)return;const j=await (await fetch('/api/job')).json();S.job=j;renderJob(j);if(!j.running)refresh();else setTimeout(poll,1500)}
async function act(a,id,ask){if(ask&&!confirm(ask))return;const r=await post('/api/action',{action:a,id});
 if(!r.ok){alert(r.error);return}if(a==='packs_folder')return;showJob=true;await refresh();poll()}
$('bSetup').onclick=()=>act('setup',null,'Check this PC and prepare the starting case? Takes about 5 minutes.');
$('bStart').onclick=()=>act('start');
$('bStopA').onclick=()=>act('stop_after',null,'Stop when the current run ends?');
$('bStopN').onclick=()=>act('stop_now',null,'Stop the current run now? It saves its state first and continues from there on the next Start.');
$('bUpd').onclick=()=>act('update',null,'Get the latest scripts and run lists from GitHub?');
$('bGpu').onclick=()=>act('gpu');$('bLog').onclick=()=>act('log');$('bPacks').onclick=()=>act('packs_folder');
$('qB').onclick=e=>{const b=e.target.closest('button');if(!b)return;const d=b.dataset;
 if(d.up){const k=+d.up;[Q[k-1],Q[k]]=[Q[k],Q[k-1]]}else if(d.dn){const k=+d.dn;[Q[k+1],Q[k]]=[Q[k],Q[k+1]]}
 else if(d.rm){Q=Q.filter(x=>x!==d.rm);TK.delete(d.rm)}
 else if(d.pk){act('pack',d.pk);return}else if(d.pa){act('pack_all',d.pa,'Pack every saved time step of '+d.pa+'? 13 to 19 GB; check the free disk first.');return}
 renderQ()};
$('aB').onchange=e=>{const id=e.target.dataset.ck;if(!id)return;const r=runOf(id);
 if(e.target.checked){const others=r.owners.filter(h=>h!==S.host);
  if(others.length&&!confirm(id+' is on '+others.join(', ')+"'s list. Take it over for this PC?\n\nOnly do this if the project owner agreed: tell them, so "+others.join(', ')+' does not run it too.')){e.target.checked=false;return}
  if(others.length)TK.add(id);Q.push(id)}else{Q=Q.filter(x=>x!==id);TK.delete(id)}renderQ()};
$('fTxt').oninput=renderA;$('fFree').onchange=renderA;
$('bUndo').onclick=()=>{Q=[...S.queue];TK.clear();$('msg').textContent='';renderQ()};
$('bSave').onclick=async()=>{const r=await post('/api/queue',{ids:Q,takeover:[...TK]});const m=$('msg');
 if(r.ok){m.className='msg okm';m.textContent=r.msg;TK.clear();Q=null;await refresh()}else{m.className='msg err';m.textContent='Not saved: '+r.error}};
refresh();setInterval(()=>{if(!S||!S.job.running)refresh()},30000);
</script></body></html>'''

if __name__ == '__main__':
    main()
