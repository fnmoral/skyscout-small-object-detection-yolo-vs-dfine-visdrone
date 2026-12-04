'''SkyScout: do transformers beat CNNs on tiny objects? Fine-tunes and benchmarks YOLO and D-FINE on VisDrone.

Terminal usage:
    python skyscout.py status
    python skyscout.py all
    python skyscout.py run dfine_full_640
    python skyscout.py eval yolo11s_640 --split test --sahi
    python skyscout.py time dfine_full_640
    python skyscout.py report
    python skyscout.py compare     (side-by-side figures of the main models)
    python skyscout.py samples     (test images + clip into samples/ for the demo)
    python skyscout.py videos      (real demo clips from the VisDrone2019-VID zip into samples/)
    python skyscout.py pack        (zip the demo models to share, fetch downloads them again)
    python skyscout.py demo

All settings live in config.yaml. Every step writes its state to results/progress so a run can
continue after a disconnect or on another machine.
'''
import os

os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import argparse
import contextlib
import csv
import gc
import io
import json
import math
import pickle
import platform
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / 'downloads'
RUNS = ROOT / 'runs'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
PROGRESS = RESULTS / 'progress'
PLOTS = RESULTS / 'plots'
COMPARE = RESULTS / 'compare'
SAMPLES = ROOT / 'samples'   # a few test images and a short clip kept in git, so the demo works without the dataset
os.environ.setdefault('KAGGLEHUB_CACHE', str(DOWNLOADS / 'kagglehub'))

# Validated categorical palette (fixed order) plus text and grid tokens for plots
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
BOX_COLORS = PALETTE + ['#00a3c4', '#8a5a00']
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'


def load_config(path=ROOT / 'config.yaml'):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def detect_profile():
    forced = os.environ.get('SKYSCOUT_PROFILE')
    if forced:
        return forced
    if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ:
        return 'colab'
    # WSL reports Linux too, but it is the local PC
    if platform.system() == 'Linux' and 'microsoft' not in platform.release().lower():
        return 'server'
    return 'local'


CFG = load_config()
PROFILE = detect_profile()
PROF = CFG['profiles'][PROFILE]
NAMES = CFG['dataset']['names']
NC = len(NAMES)


def reload_config():
    '''Re-read config.yaml after editing it in a running notebook.'''
    global CFG, PROF
    CFG = load_config()
    PROF = CFG['profiles'][PROFILE]
    return CFG


# Small helpers: time, paths, json files, log, seeds

def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return rel(o)
    return str(o)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_text(path, text):
    # Write to a temp file first so an interruption never leaves a half-written file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, default=_json_default))


def append_csv(path, row):
    '''Add one row to a csv file, writing the header first if the file is new.'''
    new = not Path(path).exists()
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def log(msg):
    line = f'[{now()}] [{PROFILE}] {msg}'
    print(line)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def seed_everything(seed=None):
    seed = CFG['seed'] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if 'torch' in sys.modules:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if 'keras' in sys.modules:
        import keras
        keras.utils.set_random_seed(seed)
    return seed


# Devices

def torch_device():
    try:
        import torch
    except ImportError:
        return 'cpu'
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, 'mps', None)
    return 'mps' if mps is not None and mps.is_available() else 'cpu'


_GPU = []

def gpu_name():
    '''GPU model, read from nvidia-smi so no framework has to start CUDA just to ask.'''
    if _GPU:
        return _GPU[0]
    name = 'cpu'
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
        lines = [x.strip() for x in out.stdout.splitlines() if x.strip()]
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
        if lines:
            name = lines[int(visible)] if visible.isdigit() and int(visible) < len(lines) else lines[0]
    except (OSError, subprocess.SubprocessError):
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available():
            name = sys.modules['torch'].cuda.get_device_name(0)
    # a profile can hide the exact GPU model in every saved result (public repos)
    if name != 'cpu' and PROF.get('device_label'):
        name = PROF['device_label']
    _GPU.append(name)
    return name


def device_name(family):
    '''Device a model family actually runs on (TensorFlow has no GPU on native Windows, PyTorch does).'''
    if family == 'yolo':
        return gpu_name() if torch_device() != 'cpu' else 'cpu'
    return gpu_name() if setup_tf().config.list_physical_devices('GPU') else 'cpu'


def free_gpu():
    '''Release cached PyTorch GPU memory so a TensorFlow step can use it next.'''
    gc.collect()
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def environment():
    vers = {'python': platform.python_version()}
    for m in ('numpy', 'tensorflow', 'keras', 'keras_hub', 'torch', 'ultralytics'):
        if m in sys.modules:
            vers[m] = getattr(sys.modules[m], '__version__', '?')
    return {'profile': PROFILE, 'os': platform.system(), 'gpu': gpu_name(), 'versions': vers, 'time': now()}


def fit_verbose():
    # Progress bars flood log files, so use one line per epoch outside notebooks
    return 1 if ('ipykernel' in sys.modules or sys.stdout.isatty()) else 2


def gpu_temp():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20)
        return float(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def peak_gpu_mem(family):
    '''Peak GPU memory (GB) allocated by this process so far, None on CPU.'''
    try:
        if family == 'yolo':
            import torch
            return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
        import tensorflow as tf
        return round(tf.config.experimental.get_memory_info('GPU:0')['peak'] / 1e9, 2)
    except Exception:
        return None


# Progress tracking: one small json per step, so folders from different machines merge cleanly

def step_status(name):
    return read_json(PROGRESS / f'{name}.json', {})


def is_done(name):
    return step_status(name).get('status') == 'done'


# Steps running in this process: name -> (session start, seconds from earlier sessions)
_ACTIVE = {}

def step_elapsed(name):
    '''Wall time of a step summed over all sessions (time after the last heartbeat of a killed session is lost).'''
    if name in _ACTIVE:
        t0, prior = _ACTIVE[name]
        return round(prior + time.perf_counter() - t0, 1)
    return step_status(name).get('elapsed_s')


def fmt_dur(sec):
    if not sec:
        return '-'
    if sec < 60:
        return f'{sec:.0f} s'
    return f'{sec / 3600:.1f} h' if sec >= 3600 else f'{sec / 60:.1f} min'


def mark(name, status, quiet=False, **extra):
    d = step_status(name)
    if status == 'running' and d.get('status') != 'running':
        d['started'] = now()
        d.pop('error', None)
    d.update(extra)
    if name in _ACTIVE:
        d['elapsed_s'] = step_elapsed(name)
    d.update(step=name, status=status, profile=PROFILE, gpu=gpu_name(), updated=now())
    if status == 'done':
        d['finished'] = now()
    write_json(PROGRESS / f'{name}.json', d)
    if not quiet:
        log(f'{name}: {status}' + (f' after {fmt_dur(d["elapsed_s"])}' if status != 'running' and d.get('elapsed_s') else ''))
    write_status()


def progress(name, **info):
    '''Heartbeat (epoch, loss, elapsed time) while a step runs through run_step.'''
    if name in _ACTIVE:
        mark(name, 'running', quiet=True, **info)


def progress_peak_mem(name, family):
    '''Highest peak GPU memory over all sessions of a training step, kept in its progress json.'''
    peaks = [p for p in (step_status(name).get('peak_mem_gb'), peak_gpu_mem(family)) if p]
    return max(peaks) if peaks else None


_COOL = {}

def cool_down(step=None):
    '''Cooling break at an epoch end, after the checkpoint is saved (profile cooldown). Not counted as train time.'''
    cd = PROF.get('cooldown') or {}
    if not cd:
        return
    _COOL.setdefault('since', time.time())
    worked, temp = (time.time() - _COOL['since']) / 60, gpu_temp()
    hot = bool(cd.get('max_gpu_temp')) and temp is not None and temp >= cd['max_gpu_temp']
    due = bool(cd.get('every_minutes')) and worked >= cd['every_minutes']
    if not (hot or due):
        return
    why = f'GPU at {temp:.0f} C' if hot else f'{worked:.0f} min of training'
    log(f'cooldown break: {why}, pausing {cd["pause_minutes"]} min (until the GPU is under {cd["resume_gpu_temp"]} C)')
    t0 = time.time()
    if step:
        progress(step, cooldown_since=now())
    # Pause at least pause_minutes, longer while the GPU is still hot (capped at 3x)
    while True:
        time.sleep(30)
        waited, temp = time.time() - t0, gpu_temp()
        cool = temp is None or temp < cd['resume_gpu_temp']
        if (waited >= 60 * cd['pause_minutes'] and cool) or waited >= 180 * cd['pause_minutes']:
            break
    paused = time.time() - t0
    for k, (start, prior) in list(_ACTIVE.items()):
        _ACTIVE[k] = (start + paused, prior)
    _COOL['since'] = time.time()
    if step:
        d = step_status(step)
        progress(step, cooldown_s=round(d.get('cooldown_s', 0) + paused), cooldown_since=None)
    log(f'cooldown break over after {fmt_dur(paused)} (GPU at {temp or 0:.0f} C)')


def run_step(name, fn, *args, redo=False, **kwargs):
    '''Run fn once and record it. Skips steps already marked done unless redo=True (passed on to fn).'''
    old = step_status(name)
    if old.get('status') == 'done' and not redo:
        print(f'Skip {name}: already done ({fmt_dur(old.get("elapsed_s"))})')
        return None
    fresh = redo or old.get('status') == 'done'
    _ACTIVE[name] = (time.perf_counter(), 0.0 if fresh else old.get('elapsed_s') or 0.0)
    sessions = 1 if fresh else old.get('sessions', 0) + 1
    mark(name, 'running', sessions=sessions)
    try:
        out = fn(*args, redo=redo, **kwargs)
        mark(name, 'done')
        return out
    except KeyboardInterrupt:
        mark(name, 'interrupted')
        raise
    except Exception as e:
        mark(name, 'failed', error=f'{type(e).__name__}: {e}'[:500])
        raise
    finally:
        _ACTIVE.pop(name, None)
        free_gpu()


# Experiment settings from config.yaml

def experiment(name):
    if name not in CFG['experiments']:
        raise KeyError(f'Unknown experiment {name}, check config.yaml')
    return {'name': name, **CFG['experiments'][name]}


def allowed_here(e):
    return PROFILE in e.get('run_on', list(CFG['profiles']))


def resolve_setup(e):
    if e.get('setup') != 'best':
        return e['setup'], None
    best = best_dfine()
    if best is None:
        need = ', '.join(CFG['dfine_setup_compare'])
        raise RuntimeError(f'Recommended: train and evaluate {need} first, {e["name"]} uses the best of them')
    return experiment(best)['setup'], best


def epochs_for(e):
    '''Epochs for an experiment: profile override by name, then the experiment, then profile per family, then defaults.'''
    prof = PROF.get('epochs') or {}
    if e['name'] in prof:
        return prof[e['name']]
    if 'epochs' in e:
        return e['epochs']
    return prof.get(e['family'], CFG[e['family']]['epochs'])


def batch_for(family, imgsz):
    table = PROF[f'{family}_batch']
    return table.get(imgsz) or table.get(str(imgsz)) or min(table.values())


def save_run_config(name, params):
    path = RUNS / name / 'run_config.json'
    d = read_json(path, {'experiment': name, 'sessions': []})
    d['params'] = params
    d['config'] = CFG['experiments'][name]
    d['sessions'].append(environment())
    write_json(path, d)


def model_path(name):
    ext = '.pt' if experiment(name)['family'] == 'yolo' else '.weights.h5'
    return MODELS / f'{name}{ext}'


def eval_dir(name, split, sahi=False):
    return RESULTS / name / (f'{split}_sahi' if sahi else split)


def metrics_for(name, split, sahi=False):
    return read_json(eval_dir(name, split, sahi) / 'metrics.json')


def best_dfine():
    '''Name of the D-FINE setup with the best val mAP50-95, or None if any is missing.'''
    split = CFG['evaluation']['select_split']
    scores = {n: (metrics_for(n, split) or {}).get('map50_95') for n in CFG['dfine_setup_compare']}
    if any(v is None for v in scores.values()):
        return None
    return max(scores, key=scores.get)


def resolve_name(name):
    return best_dfine() if name == 'best' else name


def warm_start(name):
    '''Experiment whose fine-tuned weights this one continues from (init_from), or None.'''
    init = CFG['experiments'][name].get('init_from')
    return resolve_name(init) if init else None


def warm_chain(name):
    '''All runs this one continues from, oldest first (e.g. dfine_full_640, dfine_best_long_640).'''
    chain, n = [], warm_start(name)
    while n:
        chain.insert(0, n)
        n = warm_start(n)
    return chain


def chain_totals(name, split):
    '''Train seconds and epochs summed over a run and every run it continues from, plus its own share.'''
    ms = [metrics_for(n, split) for n in warm_chain(name) + [name]]
    if not all(ms):
        return None
    own = ms[-1]
    return {'train_seconds': sum(m.get('train_seconds') or 0 for m in ms),
            'epochs': '+'.join(str(m.get('epochs_trained')) for m in ms),
            'own_seconds': own.get('train_seconds'), 'own_epochs': own.get('epochs_trained')}


def best_conf(name, split=None):
    '''Confidence with the best mean F1 on the report split (score scales differ between models), else the demo default.'''
    m = metrics_for(name, split or CFG['evaluation']['report_split']) if name else None
    return round(m['best_conf'], 2) if m and m.get('best_conf') else CFG['demo']['conf']


# Status file for humans (and for picking up work on another machine)

def write_status():
    rows = ['| Experiment | Run on | Model saved | Val mAP50-95 | Test mAP50-95 | Test SAHI | Train step | Train time | Eval time |',
            '|---|---|---|---|---|---|---|---|---|']

    def fmt(m):
        return f'{100 * m["map50_95"]:.2f}' if m else '-'

    for name, e in CFG['experiments'].items():
        st = step_status(f'train_{name}')
        train = st.get('status', '-')
        if st.get('epoch'):
            train += f' (epoch {st["epoch"]}/{st.get("epochs", "?")})'
        rows.append(f'| {name} | {", ".join(e.get("run_on", ["any"]))} | {"yes" if model_path(name).exists() else "no"} | '
                    f'{fmt(metrics_for(name, "val"))} | {fmt(metrics_for(name, "test"))} | '
                    f'{fmt(metrics_for(name, "test", True))} | {train} | {fmt_dur(st.get("elapsed_s"))} | '
                    f'{fmt_dur(sum(step_status(f"eval_{name}_{s}").get("elapsed_s") or 0 for s in CFG["evaluation"]["splits"]))} |')
    recent = sorted(PROGRESS.glob('*.json'), key=lambda p: p.stat().st_mtime)[-12:] if PROGRESS.exists() else []
    steps = [f'- {d.get("updated")} `{d.get("step")}` {d.get("status")} on {d.get("profile")}'
             + (f', {fmt_dur(d["elapsed_s"])}' if d.get('elapsed_s') else '') + (f' ({d["error"]})' if d.get('error') else '') for d in (read_json(p, {}) for p in reversed(recent))]
    text = ('### SkyScout status\n\nAuto-generated by skyscout.py, do not edit. '
            f'Updated {now()} on profile `{PROFILE}`.\n\n'
            'A step left as `running` with an old date was cut off (for example a Colab disconnect). '
            'Run it again and it continues from the last saved epoch. Times are wall time summed over all sessions.\n\n'
            + '\n'.join(rows) + '\n\n#### Recent steps\n\n' + ('\n'.join(steps) or '- none yet') + '\n')
    write_text(RESULTS / 'STATUS.md', text)
    return text


def show_status():
    text = write_status()
    try:
        from IPython.display import Markdown, display
        if 'ipykernel' in sys.modules:
            display(Markdown(text))
            return None
    except ImportError:
        pass
    print(text)
    return None


# Downloads and dataset

def download(url, dest):
    '''Download once into downloads/. Partial files are resumed.'''
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-'} if start else {})
    print(f'Downloading {dest.name}')
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            if start and r.status != 206:
                start = 0
            total = int(r.headers.get('Content-Length') or 0) + start
            done, shown = start, start
            with open(part, 'ab' if start else 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total and done - shown >= total / 10:
                        print(f'  {100 * done / total:.0f}% of {total / 1e6:.0f} MB')
                        shown = done
    except urllib.error.HTTPError as e:
        if e.code != 416:
            raise
    os.replace(part, dest)
    return dest


def data_dir():
    fast = PROF.get('data_dir')
    return Path(os.path.expanduser(fast)) / 'VisDrone' if fast else DOWNLOADS / 'VisDrone'


def split_dir(split):
    return data_dir() / CFG['dataset']['splits'][split]


def prepare_dataset():
    '''Download, extract and convert VisDrone. Safe to call many times, finished parts are skipped.'''
    base = CFG['dataset']['base_url']
    for split, folder in CFG['dataset']['splits'].items():
        sdir = split_dir(split)
        if not (sdir / 'coco.json').exists():
            if not (sdir / '.extracted').exists():
                zpath = download(f'{base}/{folder}.zip', DOWNLOADS / 'zips' / f'{folder}.zip')
                print(f'Extracting {zpath.name} to {sdir.parent}')
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(sdir.parent)
                if not (sdir / 'images').exists():
                    raise FileNotFoundError(f'{sdir / "images"} missing after extracting {zpath.name}')
                (sdir / '.extracted').write_text(now())
            convert_split(sdir)
    return data_yaml()


def convert_split(sdir):
    '''VisDrone txt annotations -> YOLO labels and one COCO json (used by D-FINE and the evaluator).'''
    from PIL import Image
    drop = set(CFG['dataset']['drop_categories'])
    (sdir / 'labels').mkdir(exist_ok=True)
    images, anns = [], []
    files = sorted((sdir / 'annotations').glob('*.txt'))
    print(f'Converting {len(files)} annotation files in {sdir.name}')
    for iid, ann_file in enumerate(files, 1):
        img_path = sdir / 'images' / f'{ann_file.stem}.jpg'
        with Image.open(img_path) as im:
            w, h = im.size
        lines = []
        for row in ann_file.read_text().strip().splitlines():
            v = [x for x in row.strip().split(',') if x != '']
            if len(v) < 6:
                continue
            x, y, bw, bh, score, cat = map(int, v[:6])
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            if cat in drop or score == 0 or x2 <= x1 or y2 <= y1:
                continue
            c = cat - 1
            lines.append(f'{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}')
            anns.append({'id': len(anns) + 1, 'image_id': iid, 'category_id': c + 1,
                         'bbox': [x1, y1, x2 - x1, y2 - y1], 'area': (x2 - x1) * (y2 - y1), 'iscrowd': 0})
        (sdir / 'labels' / f'{ann_file.stem}.txt').write_text('\n'.join(lines))
        images.append({'id': iid, 'file_name': img_path.name, 'width': w, 'height': h})
    cats = [{'id': i + 1, 'name': n} for i, n in enumerate(NAMES)]
    write_json(sdir / 'coco.json', {'images': images, 'annotations': anns, 'categories': cats})


def data_yaml(fraction=1.0):
    '''Ultralytics data file. fraction < 1 trains on the same random images as D-FINE (listed in a txt file).'''
    s = CFG['dataset']['splits']
    d = {'path': data_dir().as_posix(), 'names': dict(enumerate(NAMES))}
    d.update({k: f'{v}/images' for k, v in s.items()})
    path = data_dir() / 'skyscout_data.yaml'
    if fraction < 1.0:
        pct = round(100 * fraction)
        ims = train_subset(load_coco('train')['images'], fraction, np.random.default_rng(CFG['seed']))
        lst = data_dir() / f'train_{pct}.txt'
        write_text(lst, ''.join((split_dir('train') / 'images' / im['file_name']).as_posix() + '\n' for im in ims))
        d['train'], path = lst.name, data_dir() / f'skyscout_data_{pct}.yaml'
    write_text(path, yaml.safe_dump(d, sort_keys=False))
    return path


_COCO = {}

def load_coco(split):
    if split not in _COCO:
        path = split_dir(split) / 'coco.json'
        if not path.exists():
            prepare_dataset()
        _COCO[split] = read_json(path)
    return _COCO[split]


def train_subset(ims, fraction, rng):
    '''Random share of the images. The seeded rng's first draw, so YOLO and D-FINE get the same images.'''
    if fraction >= 1.0:
        return ims
    keep = set(rng.choice(len(ims), int(round(len(ims) * fraction)), replace=False).tolist())
    return [im for i, im in enumerate(ims) if i in keep]


def gt_by_image(coco):
    out = {im['id']: ([], []) for im in coco['images']}
    for a in coco['annotations']:
        x, y, w, h = a['bbox']
        out[a['image_id']][0].append([x, y, x + w, y + h])
        out[a['image_id']][1].append(a['category_id'] - 1)
    return {k: (np.array(b, 'float32').reshape(-1, 4), np.array(c, int)) for k, (b, c) in out.items()}


def read_rgb(path):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def dataset_summary():
    '''Object counts and size mix per split, saved to results/dataset_summary.md.'''
    lines = ['| Split | Images | Objects | Objects per image | Small (<32 px) | Medium | Large |', '|---|---|---|---|---|---|---|']
    per_class = {}
    for split in CFG['dataset']['splits']:
        coco = load_coco(split)
        areas = np.array([a['area'] for a in coco['annotations']], float)
        n, k = len(coco['images']), len(areas)
        small, med = np.mean(areas < 32 ** 2), np.mean((areas >= 32 ** 2) & (areas < 96 ** 2))
        lines.append(f'| {split} | {n} | {k} | {k / max(n, 1):.1f} | {100 * small:.1f}% | {100 * med:.1f}% | {100 * (1 - small - med):.1f}% |')
        per_class[split] = np.bincount([a['category_id'] - 1 for a in coco['annotations']], minlength=NC)
    lines += ['', '| Class | ' + ' | '.join(per_class) + ' |', '|---|' + '---|' * len(per_class)]
    for k, n in enumerate(NAMES):
        lines.append(f'| {n} | ' + ' | '.join(str(v[k]) for v in per_class.values()) + ' |')
    text = '### VisDrone2019-DET summary\n\n' + '\n'.join(lines) + '\n'
    write_text(RESULTS / 'dataset_summary.md', text)
    print(text)
    return text


# YOLO (Ultralytics, PyTorch)

def ultralytics_setup():
    from ultralytics import settings
    (DOWNLOADS / 'weights').mkdir(parents=True, exist_ok=True)
    settings.update({'weights_dir': str(DOWNLOADS / 'weights'), 'runs_dir': str(RUNS), 'datasets_dir': str(DOWNLOADS)})


def yolo_weights(fname):
    '''COCO-pretrained YOLO weights, downloaded once into downloads/weights.'''
    from ultralytics.utils.downloads import attempt_download_asset
    ultralytics_setup()
    dest = DOWNLOADS / 'weights' / fname
    if not dest.exists():
        attempt_download_asset(str(dest))
    return dest


def yolo_ckpt_state(last):
    if not last.exists():
        return 'missing'
    import torch
    ck = torch.load(last, map_location='cpu', weights_only=False)
    return 'resumable' if ck.get('optimizer') is not None and ck.get('epoch', -1) >= 0 else 'finished'


def patch_yolo_ckpt(last, updates):
    # Checkpoints store absolute paths, rewrite them so a run can resume on a different machine
    import torch
    ck = torch.load(last, map_location='cpu', weights_only=False)
    args = ck.get('train_args') or {}
    if 'save_dir' in args:
        updates = {**updates, 'save_dir': str(last.parent.parent)}
    if all(args.get(k) == v for k, v in updates.items()):
        return
    args.update(updates)
    ck['train_args'] = args
    torch.save(ck, last)


def yolo_args(e):
    hp = {**CFG['yolo'], **e.get('overrides', {}), 'epochs': epochs_for(e)}
    imgsz = e['imgsz']
    prepare_dataset()
    # Ultralytics' own fraction keeps the first images (sorted by scene), so the subset comes from data_yaml
    return {**hp, 'data': str(data_yaml(e.get('fraction', 1.0))), 'imgsz': imgsz, 'batch': batch_for('yolo', imgsz),
            'workers': PROF['workers'], 'device': torch_device(), 'project': str(RUNS), 'name': e['name'],
            'exist_ok': True, 'seed': CFG['seed']}


def train_yolo(name, redo=False):
    from ultralytics import YOLO
    e, final = experiment(name), model_path(name)
    if final.exists() and not redo:
        print(f'{name}: fine-tuned model already saved at {rel(final)}')
        return final
    run_dir = RUNS / name
    if redo and run_dir.exists():
        shutil.rmtree(run_dir)
    ultralytics_setup()
    seed_everything()
    args = yolo_args(e)
    save_run_config(name, args)
    last, best = run_dir / 'weights' / 'last.pt', run_dir / 'weights' / 'best.pt'
    step, clock = f'train_{name}', {}

    def on_epoch_start(tr):
        clock['t0'] = time.perf_counter()

    def on_epoch(tr):
        # Ultralytics calls this once more after the final validation of best.pt, skip that one
        if tr.epoch + 1 > tr.epochs:
            return
        # epoch time with validation, taken before any cooldown break
        if 't0' in clock:
            append_csv(run_dir / 'epoch_times.csv', {'epoch': tr.epoch + 1, 'epoch_time_s': round(time.perf_counter() - clock['t0'], 1)})
        progress(step, epoch=tr.epoch + 1, epochs=tr.epochs, peak_mem_gb=progress_peak_mem(step, 'yolo'),
                 val_map50_95=round(float((tr.metrics or {}).get('metrics/mAP50-95(B)', 0)), 4))
        # last.pt is already saved when this callback runs
        cool_down(step)

    state = yolo_ckpt_state(last)
    if state == 'resumable':
        log(f'{name}: resuming from {rel(last)}')
        patch_yolo_ckpt(last, {k: args[k] for k in ('data', 'project', 'name', 'workers')})
        model = YOLO(str(last))
        model.add_callback('on_train_epoch_start', on_epoch_start)
        model.add_callback('on_fit_epoch_end', on_epoch)
        model.train(resume=True, batch=args['batch'], device=args['device'], workers=args['workers'])
    elif state == 'missing':
        model = YOLO(str(yolo_weights(e['weights'])))
        model.add_callback('on_train_epoch_start', on_epoch_start)
        model.add_callback('on_fit_epoch_end', on_epoch)
        model.train(**args)
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best if best.exists() else last, final)
    hist = run_dir / 'results.csv'
    trained = max(len(hist.read_text().strip().splitlines()) - 1, 0) if hist.exists() else None
    write_json(MODELS / f'{name}.json', {'experiment': name, 'family': 'yolo', 'imgsz': e['imgsz'], 'epochs': args['epochs'],
                                         'epochs_trained': trained, 'batch': args['batch'], 'train_seconds': step_elapsed(step),
                                         'peak_mem_gb': step_status(step).get('peak_mem_gb'), 'gpu': device_name('yolo'), 'profile': PROFILE, 'saved': now()})
    log(f'{name}: saved fine-tuned model to {rel(final)}')
    return final


def time_yolo_epoch(name, batches=30):
    '''Median time per training batch on a small slice, scaled to a full epoch (validation not included).'''
    from ultralytics import YOLO
    e = experiment(name)
    args = {**yolo_args(e), 'epochs': 1, 'project': str(RUNS / '_timing'), 'plots': False, 'val': False}
    n_train = len(load_coco('train')['images']) * e.get('fraction', 1.0)
    args['fraction'] = min(1.0, batches * args['batch'] / n_train)
    stamps = []
    model = YOLO(str(yolo_weights(e['weights'])))
    model.add_callback('on_train_batch_end', lambda tr: stamps.append(time.perf_counter()))
    model.train(**args)
    shutil.rmtree(RUNS / '_timing', ignore_errors=True)
    free_gpu()
    if len(stamps) < 2:
        raise RuntimeError('Too few batches to time')
    per_step = float(np.median(np.diff(stamps[min(5, len(stamps) - 2):])))
    return per_step * math.ceil(n_train / args['batch']), epochs_for(e)


class YoloRunner:
    family = 'yolo'

    def __init__(self, name):
        from ultralytics import YOLO
        self.name, self.imgsz = name, experiment(name)['imgsz']
        self.model = YOLO(str(model_path(name)))
        self.device = torch_device()
        self.max_det = CFG['evaluation']['max_det']

    def predict(self, images, conf):
        '''images: list of RGB arrays. Returns [(xyxy, scores, classes)] and summed times in ms.'''
        bgr = [np.ascontiguousarray(im[..., ::-1]) for im in images]
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, max_det=self.max_det, device=self.device, verbose=False)
        out = [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)) for r in res]
        times = {k: float(sum(r.speed[k] for r in res)) for k in ('preprocess', 'inference', 'postprocess')}
        return out, times

    def params(self):
        return int(sum(p.numel() for p in self.model.model.parameters()))

    def gflops(self):
        from ultralytics.utils.torch_utils import get_flops
        return float(get_flops(self.model.model, self.imgsz))


# D-FINE (KerasHub, TensorFlow)

_TF = {}

def setup_tf():
    # torchvision must load before TF: the other order crashes on two LLVM copies when YOLO or SAHI NMS runs later
    if 'tensorflow' not in sys.modules:
        with contextlib.suppress(ImportError):
            import torchvision  # noqa: F401
    import tensorflow as tf
    if 'ready' not in _TF:
        for g in tf.config.list_physical_devices('GPU'):
            with contextlib.suppress(RuntimeError):
                tf.config.experimental.set_memory_growth(g, True)
        _TF['ready'] = True
    return tf


def dfine_classes():
    '''Builds the D-FINE subclass and optimizer on first use so YOLO-only runs never import TensorFlow.'''
    if 'classes' in _TF:
        return _TF['classes']
    tf = setup_tf()
    import keras
    import keras_hub
    from keras_hub.src.models.d_fine import d_fine_loss as L
    from scipy.optimize import linear_sum_assignment
    ops = keras.ops

    def assign(cost, counts):
        # Exact Hungarian matching per image with SciPy on CPU, as in the original D-FINE
        b, q = cost.shape[:2]
        cols, ok = np.zeros((b, q), np.int32), np.zeros((b, q), bool)
        for i in range(b):
            n = int(counts[i])
            if n:
                r, k = linear_sum_assignment(np.nan_to_num(cost[i, :, :n], nan=1e9, posinf=1e9, neginf=-1e9))
                cols[i, r], ok[i, r] = k, True
        return cols, ok

    class SkyDFine(keras_hub.models.DFineObjectDetector):
        '''D-FINE with a loss for a different number of boxes per image (labels of -1 are padding).
        The stock loss counts padding as objects and mixes up targets between images in a batch.'''

        def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, **kwargs):
            if 'dn_num_group' in y_pred:
                raise ValueError('Denoising queries are not supported in this loss')
            labels = ops.cast(y['labels'], 'int32')
            valid = labels >= 0
            counts = ops.sum(ops.cast(valid, 'int32'), axis=1)
            offsets = ops.expand_dims(ops.cumsum(counts) - counts, 1)
            targets = [{'labels': tf.boolean_mask(labels, valid),
                        'boxes': tf.boolean_mask(ops.cast(y['boxes'], 'float32'), valid)}]
            n_boxes = ops.maximum(ops.cast(ops.sum(counts), 'float32'), 1.0)
            # Padding sits at the end, so the first max(counts) columns hold every real box
            m = ops.max(counts)
            t_lab, t_box, t_ok = labels[:, :m], ops.cast(y['boxes'], 'float32')[:, :m], valid[:, :m]
            w, total = self.weight_dict, []

            def match(out):
                # Same cost as the KerasHub matcher, built for the whole batch at once instead of a TF loop per image
                logits, boxes = out['logits'], out['pred_boxes']
                safe = ops.maximum(t_lab, 0)
                if self.use_focal_loss:
                    p = tf.gather(ops.sigmoid(logits), safe, axis=2, batch_dims=1)
                    a, g = self.matcher_alpha, self.matcher_gamma
                    cls = a * (1 - p) ** g * -ops.log(p + 1e-8) - (1 - a) * p ** g * -ops.log(1 - p + 1e-8)
                else:
                    cls = -tf.gather(ops.softmax(logits, axis=-1), safe, axis=2, batch_dims=1)
                l1 = ops.sum(ops.abs(boxes[:, :, None] - t_box[:, None]), axis=-1)
                to_xyxy = keras.utils.bounding_boxes.convert_format
                ciou = -keras.utils.bounding_boxes.compute_ciou(
                    to_xyxy(boxes, source='center_xywh', target='xyxy')[:, :, None],
                    to_xyxy(t_box, source='center_xywh', target='xyxy')[:, None], bounding_box_format='xyxy')
                cost = self.matcher_bbox_cost * l1 + self.matcher_class_cost * cls + self.matcher_ciou_cost * ciou
                cost = ops.where(t_ok[:, None, :], cost, 1e9)
                with tf.device('/CPU:0'):
                    cols, ok = tf.numpy_function(assign, [ops.stop_gradient(cost), counts], [tf.int32, tf.bool], stateful=False)
                cols.set_shape(logits.shape[:2])
                ok.set_shape(logits.shape[:2])
                rows = ops.broadcast_to(ops.arange(ops.shape(logits)[1], dtype='int32')[None], ops.shape(cols))
                return rows, cols + offsets, ok

            def add(out, ddf=None):
                idx = match(out)
                parts = {**L.compute_vfl_loss(out, targets, idx, n_boxes, self.num_classes, self.matcher_alpha, self.matcher_gamma),
                         **L.compute_box_losses(out, targets, idx, n_boxes)}
                if ddf is not None:
                    parts.update(L.compute_local_losses(out, targets, idx, n_boxes, self.backbone, self.ddf_temperature, compute_ddf=ddf))
                total.extend(v * w[k] for k, v in parts.items() if k in w)

            logits, refs = y_pred['intermediate_logits'], y_pred['intermediate_reference_points']
            corners, init = y_pred['intermediate_predicted_corners'], y_pred['initial_reference_points']
            add({'logits': logits[:, -1], 'pred_boxes': ops.clip(refs[:, -1], 0, 1), 'pred_corners': corners[:, -1],
                 'ref_points': init[:, -1], 'teacher_corners': ops.zeros_like(corners[:, -1]),
                 'teacher_logits': ops.zeros_like(logits[:, -1])}, ddf=False)
            n_layers = self.backbone.num_decoder_layers
            for i in range(n_layers):
                add({'logits': logits[:, i], 'pred_boxes': ops.clip(refs[:, i], 0, 1), 'pred_corners': corners[:, i],
                     'ref_points': init[:, i], 'teacher_corners': corners[:, -1], 'teacher_logits': logits[:, -1]},
                    ddf=i < n_layers - 1)
            add({'logits': y_pred['enc_topk_logits'], 'pred_boxes': ops.clip(y_pred['enc_topk_bboxes'], 0, 1)})
            return ops.sum(ops.stack(total))

    class LayerwiseAdamW(keras.optimizers.AdamW):
        '''AdamW where each variable can have its own learning-rate multiplier (used for LLRD).'''

        def __init__(self, lr_scales=None, **kwargs):
            super().__init__(**kwargs)
            self._scale_by_id = lr_scales or {}
            self._scales = []

        def build(self, variables):
            super().build(variables)
            self._scales = [self._scale_by_id.get(id(v), 1.0) for v in variables]

        def update_step(self, gradient, variable, learning_rate):
            idx = self._get_variable_index(variable)
            scale = self._scales[idx] if idx < len(self._scales) else 1.0
            return super().update_step(gradient, variable, learning_rate * scale if scale != 1.0 else learning_rate)

    _TF['classes'] = (SkyDFine, LayerwiseAdamW)
    return _TF['classes']


def dfine_converter():
    '''Pixel scale and offset the pretrained D-FINE expects.'''
    if 'conv' not in _TF:
        setup_tf()
        import keras_hub
        c = keras_hub.layers.DFineImageConverter.from_preset(CFG['dfine']['preset'])
        scale = 1 / 255 if c.scale is None else c.scale
        offset = 0.0 if c.offset is None else c.offset
        _TF['conv'] = (np.array(scale, 'float32').reshape(-1), np.array(offset, 'float32').reshape(-1))
    return _TF['conv']


def build_dfine(imgsz, pretrained=True):
    '''D-FINE for 10 classes at imgsz. Pretrained weights are copied by shape, only the class heads stay random.
    (from_preset(num_classes=10) would drop the pretrained weights.)'''
    SkyDFine, _ = dfine_classes()
    import keras_hub
    src = keras_hub.models.DFineBackbone.from_preset(CFG['dfine']['preset'], load_weights=pretrained)
    cfg = src.get_config()
    cfg.update(num_labels=NC, image_shape=(imgsz, imgsz, 3), anchor_image_size=(imgsz, imgsz))
    inner = cfg['backbone'].get('config', {})
    if inner.get('image_shape') and inner['image_shape'][0] is not None:
        inner['image_shape'] = [imgsz, imgsz, 3]
    bb = keras_hub.models.DFineBackbone.from_config(cfg)
    if pretrained:
        if len(src.weights) != len(bb.weights):
            raise RuntimeError('D-FINE weight lists differ, cannot copy pretrained weights')
        copied = 0
        for a, b in zip(src.weights, bb.weights):
            if tuple(a.shape) == tuple(b.shape):
                b.assign(a.numpy())
                copied += 1
        print(f'D-FINE: copied {copied}/{len(bb.weights)} pretrained tensors (the rest are the new class heads)')
    del src
    return SkyDFine(backbone=bb, num_classes=NC, preprocessor=None)


def dfine_arrays(split, imgsz, fraction=1.0, limit=None):
    '''Image paths plus padded boxes (normalized cx, cy, w, h) and labels (-1 = padding).'''
    hp = CFG['dfine']
    coco, sdir = load_coco(split), split_dir(split)
    rng = np.random.default_rng(CFG['seed'])
    by_img = defaultdict(list)
    for a in coco['annotations']:
        by_img[a['image_id']].append(a)
    ims = train_subset(coco['images'], fraction, rng)
    if limit:
        ims = ims[:limit]
    m, paths, boxes, labels = hp['max_boxes'], [], [], []
    for im in ims:
        w, h = im['width'], im['height']
        bx, lb = [], []
        for a in by_img[im['id']]:
            x, y, bw, bh = a['bbox']
            if bw / w * imgsz < hp['min_box_px'] or bh / h * imgsz < hp['min_box_px']:
                continue
            bx.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            lb.append(a['category_id'] - 1)
        if not bx:
            continue
        bx, lb = np.array(bx, 'float32'), np.array(lb, 'int32')
        if len(lb) > m:
            pick = rng.choice(len(lb), m, replace=False)
            bx, lb = bx[pick], lb[pick]
        pb, pl = np.zeros((m, 4), 'float32'), -np.ones(m, 'int32')
        pb[:len(lb)], pl[:len(lb)] = bx, lb
        paths.append(str(sdir / 'images' / im['file_name']))
        boxes.append(pb)
        labels.append(pl)
    return paths, np.stack(boxes), np.stack(labels)


def dfine_dataset(split, imgsz, batch, training, fraction=1.0, limit=None):
    tf = setup_tf()
    paths, boxes, labels = dfine_arrays(split, imgsz, fraction, limit)
    scale, offset = dfine_converter()
    hflip = CFG['dfine']['hflip']
    ds = tf.data.Dataset.from_tensor_slices((paths, boxes, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=CFG['seed'], reshuffle_each_iteration=True)

    def load(path, b, lab):
        img = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(path), channels=3), (imgsz, imgsz))
        if training:
            flip = tf.random.uniform([]) < hflip
            img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
            b = tf.cond(flip, lambda: tf.stack([1.0 - b[:, 0], b[:, 1], b[:, 2], b[:, 3]], axis=-1), lambda: b)
        return img * scale + offset, {'boxes': b, 'labels': lab}

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch, drop_remainder=training).prefetch(tf.data.AUTOTUNE)
    return ds, len(paths) // batch


def make_dfine_optimizer(det, setup, hp, steps, epochs):
    import keras
    _, LayerwiseAdamW = dfine_classes()
    total = max(steps * epochs, 2)
    warm = min(int(steps * hp['warmup_epochs']), total - 1)
    lr = keras.optimizers.schedules.CosineDecay(initial_learning_rate=hp['lr'] * 0.01, decay_steps=total - warm,
                                                alpha=hp['min_lr_ratio'], warmup_target=hp['lr'], warmup_steps=warm)
    hgnet = det.backbone.backbone
    scales = {}
    if setup == 'frozen':
        hgnet.trainable = False
    elif setup == 'llrd':
        vs, k = hgnet.trainable_variables, hp['llrd_groups']
        for j, v in enumerate(vs):
            scales[id(v)] = hp['llrd_decay'] ** (k - min(j * k // len(vs), k - 1))
    elif setup != 'full':
        raise ValueError(f'Unknown D-FINE setup {setup}')
    return LayerwiseAdamW(lr_scales=scales, learning_rate=lr, weight_decay=hp['weight_decay'],
                          global_clipnorm=hp['clipnorm'], use_ema=hp['ema'], ema_momentum=hp['ema_momentum'])


def _dfine_prepare(name):
    '''Shared setup for training and timing: data, model, optimizer.'''
    import keras
    e = experiment(name)
    hp = {**CFG['dfine'], **e.get('overrides', {})}
    # The denoising embedding is unused (no denoising queries), so its missing gradient is expected
    warnings.filterwarnings('ignore', message='Gradients do not exist for variables')
    setup, source = resolve_setup(e)
    imgsz, epochs = e['imgsz'], epochs_for(e)
    batch = batch_for('dfine', imgsz)
    prepare_dataset()
    seed_everything()
    train_ds, steps = dfine_dataset('train', imgsz, batch, training=True, fraction=e.get('fraction', 1.0))
    val_ds, _ = dfine_dataset('val', imgsz, batch, training=False, limit=hp['val_images'])
    det = build_dfine(imgsz)
    init = e.get('init_from')
    if init:
        src = source if init == 'best' else init
        if not model_path(src).exists():
            # e.g. a fresh Colab copy: the shared release zip holds only the final D-FINE run
            fetch_models()
        if not model_path(src).exists():
            raise FileNotFoundError(f'{name} starts from {rel(model_path(src))}. Recommended: train {src} first or copy it into models/')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Skipping variable loading for optimizer')
            det.load_weights(str(model_path(src)))
        print(f'{name}: starting from fine-tuned {src}')
    opt = make_dfine_optimizer(det, setup, hp, steps, epochs)
    keras.Model.compile(det, optimizer=opt, jit_compile=hp['jit_compile'])
    params = {**hp, 'setup': setup, 'setup_from': source, 'init_from': init, 'imgsz': imgsz, 'epochs': epochs,
              'batch': batch, 'steps_per_epoch': steps, 'fraction': e.get('fraction', 1.0)}
    return det, train_ds, val_ds, params


def dfine_val_map(det, imgsz, limit=None, batch=4):
    '''Val mAP of a D-FINE model during training, same decoding and scoring as evaluate().'''
    import cv2
    tf = setup_tf()
    coco, (scale, offset) = load_coco('val'), dfine_converter()
    ims = coco['images'][:limit] if limit else coco['images']
    fwd = tf.function(lambda x: (lambda o: (o['logits'], o['pred_boxes']))(det(x, training=False)))
    dets, conf, k = {}, CFG['evaluation']['conf'], CFG['evaluation']['max_det']
    for i in range(0, len(ims), batch):
        part = ims[i:i + batch]
        imgs = [read_rgb(split_dir('val') / 'images' / im['file_name']) for im in part]
        x = np.stack([cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR) for im in imgs]).astype('float32')
        logits, boxes = fwd(tf.constant(x * scale + offset))
        logits, boxes = logits.numpy(), boxes.numpy()
        for j, im in enumerate(part):
            dets[im['id']] = decode_topk(logits[j], boxes[j], (im['height'], im['width']), k, conf)
    m, _ = coco_metrics(coco, dets)
    return m


def train_dfine(name, redo=False):
    final = model_path(name)
    if final.exists() and not redo:
        print(f'{name}: fine-tuned model already saved at {rel(final)}')
        return final
    import keras
    run_dir = RUNS / name
    if redo and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    det, train_ds, val_ds, params = _dfine_prepare(name)
    save_run_config(name, params)
    epochs, step = params['epochs'], f'train_{name}'
    # None = off, 0 = all val images, n = first n val images
    hp_map = params.get('val_map_images')

    class EpochLog(keras.callbacks.Callback):
        # Placed before CSVLogger so the epoch time also lands in history.csv
        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            logs = {} if logs is None else logs
            logs['epoch_time_s'] = round(time.perf_counter() - self.t0, 1)
            # val mAP every epoch (like YOLO), so both families get the same learning curve
            if hp_map is not None:
                t0 = time.perf_counter()
                vm = dfine_val_map(det, params['imgsz'], hp_map or None)
                logs.update(val_map50_95=round(vm['map50_95'], 4), val_map50=round(vm['map50'], 4),
                            val_ap_small=round(vm['ap_small'], 4), val_map_time_s=round(time.perf_counter() - t0, 1))
            logs['peak_mem_gb'] = progress_peak_mem(step, 'dfine')
            progress(step, epoch=epoch + 1, epochs=epochs, loss=float(logs.get('loss', 0)),
                     val_loss=float(logs.get('val_loss', 0)), val_map50_95=logs.get('val_map50_95'),
                     peak_mem_gb=logs['peak_mem_gb'])
            # BackupAndRestore runs first, so the epoch is saved before any break
            cool_down(step)

    callbacks = [
        keras.callbacks.BackupAndRestore(str(run_dir / 'backup'), delete_checkpoint=False),
        EpochLog(),
        keras.callbacks.ModelCheckpoint(str(run_dir / 'best.weights.h5'), save_weights_only=True,
                                        save_best_only=True, monitor='val_loss'),
        keras.callbacks.CSVLogger(str(run_dir / 'history.csv'), append=True),
    ]
    det.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=fit_verbose())
    MODELS.mkdir(parents=True, exist_ok=True)
    # With EMA on, fit ends by copying the EMA weights into the model, so those are saved and evaluated
    det.save_weights(str(final))
    write_json(MODELS / f'{name}.json', {'experiment': name, 'family': 'dfine', 'imgsz': params['imgsz'],
                                          'setup': params['setup'], 'setup_from': params['setup_from'],
                                          'epochs': epochs, 'batch': params['batch'], 'train_seconds': step_elapsed(step),
                                          'peak_mem_gb': step_status(step).get('peak_mem_gb'), 'gpu': device_name('dfine'), 'profile': PROFILE, 'preset': CFG['dfine']['preset'], 'saved': now()})
    log(f'{name}: saved fine-tuned model to {rel(final)}')
    del det
    keras.backend.clear_session()
    return final


def time_dfine_epoch(name, steps=30):
    import keras
    det, train_ds, _, params = _dfine_prepare(name)
    stamps = []

    class Clock(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            stamps.append(time.perf_counter())

    det.fit(train_ds.take(steps), epochs=1, callbacks=[Clock()], verbose=0)
    del det
    keras.backend.clear_session()
    per_step = float(np.median(np.diff(stamps[min(5, len(stamps) - 2):])))
    return per_step * params['steps_per_epoch'], params['epochs']


def decode_topk(logits, boxes, hw, k, conf):
    '''D-FINE post-processing: top-k over all query/class scores, no NMS.'''
    h, w = hw
    nq, nc = logits.shape
    prob = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
    k = min(k, prob.size)
    idx = np.argpartition(-prob, k - 1)[:k]
    idx = idx[np.argsort(-prob[idx])]
    idx = idx[prob[idx] >= conf]
    cx, cy, bw, bh = boxes[idx // nc].T
    xyxy = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)
    return np.clip(xyxy, 0, [w, h, w, h]).astype('float32'), prob[idx].astype('float32'), (idx % nc).astype(int)


class DFineRunner:
    family = 'dfine'

    def __init__(self, name):
        tf = setup_tf()
        meta = read_json(MODELS / f'{name}.json', {})
        self.name, self.imgsz = name, meta.get('imgsz', experiment(name)['imgsz'])
        self.det = build_dfine(self.imgsz, pretrained=False)
        with warnings.catch_warnings():
            # The saved file also holds optimizer state, which inference does not need
            warnings.filterwarnings('ignore', message='Skipping variable loading for optimizer')
            self.det.load_weights(str(model_path(name)))
        self.scale, self.offset = dfine_converter()
        self.max_det = CFG['evaluation']['max_det']
        spec = tf.TensorSpec([None, self.imgsz, self.imgsz, 3], tf.float32)
        self.forward = tf.function(self._forward, input_signature=[spec])

    def _forward(self, x):
        out = self.det(x, training=False)
        return out['logits'], out['pred_boxes']

    def predict(self, images, conf):
        import cv2
        s = self.imgsz
        t0 = time.perf_counter()
        x = np.stack([cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR) for im in images]).astype('float32')
        x = x * self.scale + self.offset
        t1 = time.perf_counter()
        logits, boxes = self.forward(x)
        logits, boxes = logits.numpy(), boxes.numpy()
        t2 = time.perf_counter()
        out = [decode_topk(logits[i], boxes[i], im.shape[:2], self.max_det, conf) for i, im in enumerate(images)]
        t3 = time.perf_counter()
        return out, {'preprocess': (t1 - t0) * 1e3, 'inference': (t2 - t1) * 1e3, 'postprocess': (t3 - t2) * 1e3}

    def params(self):
        return int(self.det.count_params())

    def gflops(self):
        '''2 x multiply-adds of all conv and dense layers in one forward pass, like Ultralytics.
        Not the TF profiler: it skips matmuls and changes between traces.'''
        import keras
        macs = [0]

        def conv(layer, x, y):
            return int(np.prod(y.shape[1:-1])) * int(np.prod(layer.kernel.shape))

        def dense(layer, x, y):
            return int(np.prod(x.shape[1:-1])) * int(np.prod(layer.kernel.shape))

        def einsum(layer, x, y):
            # product of every distinct index size in the equation, batch excluded
            ins, out = layer.equation.split('->')
            a, k = ins.split(',')
            size = {**dict(zip(a, x.shape)), **dict(zip(k, layer.kernel.shape))}
            return int(np.prod([size[c] for c in set(a + k) if c != a[0] and size[c]]))

        rules = {keras.layers.Conv2D: conv, keras.layers.Dense: dense, keras.layers.EinsumDense: einsum}
        saved = {cls: cls.call for cls in rules}

        def wrap(cls, fn):
            def call(layer, inputs, *args, **kwargs):
                y = saved[cls](layer, inputs, *args, **kwargs)
                macs[0] += fn(layer, inputs, y)
                return y
            return call

        try:
            for cls, fn in rules.items():
                cls.call = wrap(cls, fn)
            self.det(np.zeros((1, self.imgsz, self.imgsz, 3), 'float32'), training=False)
            return 2 * macs[0] / 1e9
        except Exception as e:
            print(f'FLOPs not available for {self.name}: {type(e).__name__}: {e}')
            return None
        finally:
            for cls, call in saved.items():
                cls.call = call


# Training entry points for both families

def train(name, redo=False):
    fam = experiment(name)['family']
    return train_yolo(name, redo) if fam == 'yolo' else train_dfine(name, redo)


def time_epoch(name, redo=False):
    '''Estimate one epoch (training batches only) before a full run. Saved to results/timing.json.'''
    key = f'{name}@{PROFILE}'
    timing = read_json(RESULTS / 'timing.json', {})
    e = experiment(name)
    batch = batch_for(e['family'], e['imgsz'])
    if key in timing and timing[key].get('batch') == batch and not redo:
        print(f'{name}: already timed on {PROFILE}: {timing[key]}')
        return timing[key]
    fam = e['family']
    sec, epochs = time_yolo_epoch(name) if fam == 'yolo' else time_dfine_epoch(name)
    epochs = epochs or CFG[fam]['epochs']
    timing = read_json(RESULTS / 'timing.json', {})
    timing[key] = {'epoch_min': round(sec / 60, 1), 'epochs': epochs, 'batch': batch,
                   'total_hours': round(sec * epochs / 3600, 1), 'gpu': device_name(fam), 'measured': now()}
    write_json(RESULTS / 'timing.json', timing)
    log(f'{name}: about {sec / 60:.1f} min per epoch, {sec * epochs / 3600:.1f} h for {epochs} epochs')
    return timing[f'{name}@{PROFILE}']


# Evaluation (same code for every model)

_RUNNERS = {}

def load_runner(name):
    if name not in _RUNNERS:
        if not model_path(name).exists():
            raise FileNotFoundError(f'No fine-tuned model for {name}. Recommended: train it first')
        cls = YoloRunner if experiment(name)['family'] == 'yolo' else DFineRunner
        _RUNNERS[name] = cls(name)
    return _RUNNERS[name]


def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(boxes, scores, classes, iou):
    '''Class-wise NMS, returns kept indices sorted by score.'''
    if not len(boxes):
        return np.zeros(0, int)
    # Only use a framework that is already loaded (importing torchvision after TF crashes, see setup_tf)
    shifted = boxes + classes[:, None] * (boxes.max() + 1)
    if 'torchvision' in sys.modules:
        with contextlib.suppress(ImportError):
            import torch
            import torchvision
            keep = torchvision.ops.batched_nms(torch.from_numpy(boxes).float(), torch.from_numpy(scores).float(),
                                               torch.from_numpy(classes).long(), iou)
            return keep.numpy()
    if 'tensorflow' in sys.modules:
        tf = sys.modules['tensorflow']
        with tf.device('/CPU:0'):
            keep = tf.image.non_max_suppression(shifted.astype('float32')[:, [1, 0, 3, 2]], scores.astype('float32'),
                                                len(scores), iou_threshold=iou)
        return keep.numpy().astype(int)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        order = rest[box_iou(shifted[i:i + 1], shifted[rest])[0] <= iou]
    return np.array(keep, int)


def tile_windows(h, w, tile, overlap):
    step = max(int(tile * (1 - overlap)), 1)

    def starts(n):
        if n <= tile:
            return [0]
        s = list(range(0, n - tile + 1, step))
        return s if s[-1] == n - tile else s + [n - tile]

    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in starts(h) for x in starts(w)]


def sahi_predict(runner, img, conf):
    '''SAHI-style tiled inference: detect on overlapping tiles (plus the full image), then merge with NMS.'''
    sc = CFG['sahi']
    h, w = img.shape[:2]
    wins = tile_windows(h, w, sc['tile'], sc['overlap'])
    crops = [img[y1:y2, x1:x2] for x1, y1, x2, y2 in wins]
    offs = [(x1, y1) for x1, y1, _, _ in wins]
    if sc['include_full_image']:
        crops.append(img)
        offs.append((0, 0))
    bs, ss, cs, times = [], [], [], defaultdict(float)
    for i in range(0, len(crops), sc['batch']):
        out, t = runner.predict(crops[i:i + sc['batch']], conf)
        for k, v in t.items():
            times[k] += v
        for (b, s, c), (ox, oy) in zip(out, offs[i:i + sc['batch']]):
            bs.append(b + np.array([ox, oy, ox, oy], 'float32'))
            ss.append(s)
            cs.append(c)
    b, s, c = np.concatenate(bs), np.concatenate(ss), np.concatenate(cs)
    t0 = time.perf_counter()
    keep = nms(b, s, c, sc['merge_iou'])[:CFG['evaluation']['max_det']]
    times['postprocess'] += (time.perf_counter() - t0) * 1e3
    return (b[keep], s[keep], c[keep]), dict(times)


def coco_metrics(coco, dets):
    '''COCO mAP, AP by object size and per-class AP via pycocotools.'''
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = set(dets)
    gt_dict = {'images': [im for im in coco['images'] if im['id'] in ids],
               'annotations': [a for a in coco['annotations'] if a['image_id'] in ids],
               'categories': coco['categories']}
    rows = [np.column_stack([np.full(len(s), iid), b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], s, c + 1])
            for iid, (b, s, c) in dets.items() if len(s)]
    zero = {k: 0.0 for k in ('map50_95', 'map50', 'map75', 'ap_small', 'ap_medium', 'ap_large')}
    if not rows:
        return zero, [{'class': n, 'ap50': 0.0, 'ap50_95': 0.0, 'ap_small': 0.0} for n in NAMES]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_dict
        gt.createIndex()
        dt = gt.loadRes(np.concatenate(rows))
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.maxDets = [1, 10, CFG['evaluation']['max_det']]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval['precision']

    def ap(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else 0.0

    m = {'map50_95': ap(p[:, :, :, 0, -1]), 'map50': ap(p[0, :, :, 0, -1]), 'map75': ap(p[5, :, :, 0, -1]),
         'ap_small': ap(p[:, :, :, 1, -1]), 'ap_medium': ap(p[:, :, :, 2, -1]), 'ap_large': ap(p[:, :, :, 3, -1])}
    per_class = [{'class': n, 'ap50': ap(p[0, :, k, 0, -1]), 'ap50_95': ap(p[:, :, k, 0, -1]),
                  'ap_small': ap(p[:, :, k, 1, -1])} for k, n in enumerate(NAMES)]
    return m, per_class


def precision_recall_f1(gts, dets):
    '''Precision and recall at IoU 0.5, taken at the confidence with the best mean F1 (as Ultralytics reports).'''
    thr = CFG['evaluation']['pr_iou']
    confs, tps, pcls, n_gt = [], [], [], np.zeros(NC)
    for iid, (gb, gc) in gts.items():
        n_gt += np.bincount(gc, minlength=NC)
        b, s, c = dets.get(iid, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        order = np.argsort(-s)
        b, s, c = b[order], s[order], c[order]
        tp = np.zeros(len(s), bool)
        if len(s) and len(gb):
            iou = box_iou(b, gb)
            iou[c[:, None] != gc[None, :]] = 0
            used = np.zeros(len(gb), bool)
            for i in np.where(iou.max(1) >= thr)[0]:
                row = np.where(used, 0, iou[i])
                j = row.argmax()
                if row[j] >= thr:
                    used[j], tp[i] = True, True
        confs.append(s)
        tps.append(tp)
        pcls.append(c)
    conf, tp, pc = np.concatenate(confs), np.concatenate(tps), np.concatenate(pcls)
    x = np.linspace(0, 1, 1000)
    p_curve, r_curve = np.zeros((NC, 1000)), np.zeros((NC, 1000))
    for k in range(NC):
        sel = pc == k
        if not sel.any() or n_gt[k] == 0:
            continue
        order = np.argsort(-conf[sel])
        ctp = np.cumsum(tp[sel][order])
        cfp = np.cumsum(~tp[sel][order])
        recall, precision = ctp / n_gt[k], ctp / (ctp + cfp)
        p_curve[k] = np.interp(-x, -conf[sel][order], precision, left=1)
        r_curve[k] = np.interp(-x, -conf[sel][order], recall, left=0)
    valid = n_gt > 0
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
    i = int(f1[valid].mean(0).argmax())
    p, r = float(p_curve[valid, i].mean()), float(r_curve[valid, i].mean())
    return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r + 1e-16), 'best_conf': float(x[i])}


def confusion_matrix(gts, dets):
    '''Rows = predicted, columns = true, last index = background (same layout as Ultralytics).'''
    ev = CFG['evaluation']
    m = np.zeros((NC + 1, NC + 1))
    for iid, (gb, gc) in gts.items():
        b, s, c = dets.get(iid, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        keep = s >= ev['cm_conf']
        b, c = b[keep], c[keep]
        if not len(c):
            np.add.at(m, (NC, gc), 1)
            continue
        if not len(gc):
            np.add.at(m, (c, NC), 1)
            continue
        iou = box_iou(gb, b)
        gi, pi = np.where(iou > ev['cm_iou'])
        if len(gi):
            order = np.argsort(-iou[gi, pi])
            gi, pi = gi[order], pi[order]
            _, first = np.unique(pi, return_index=True)
            gi, pi = gi[np.sort(first)], pi[np.sort(first)]
            _, first = np.unique(gi, return_index=True)
            gi, pi = gi[first], pi[first]
        np.add.at(m, (c[pi], gc[gi]), 1)
        np.add.at(m, (NC, np.delete(gc, gi)), 1)
        np.add.at(m, (np.delete(c, pi), NC), 1)
    return m


def sample_ids(split):
    '''Fixed test images with many objects, reused in every sample figure.'''
    coco = load_coco(split)
    counts = defaultdict(int)
    for a in coco['annotations']:
        counts[a['image_id']] += 1
    busy = sorted(i for i, n in counts.items() if n >= 50) or sorted(counts)
    rng = np.random.default_rng(CFG['seed'])
    k = min(CFG['evaluation']['sample_images'], len(busy))
    return sorted(rng.choice(busy, k, replace=False).tolist())


def evaluate(name, split=None, sahi=False, redo=False):
    '''Run one fine-tuned model on a split and save metrics, tables and plots in results/<name>/<split>.'''
    ev = CFG['evaluation']
    split = split or ev['report_split']
    out_dir = eval_dir(name, split, sahi)
    if (out_dir / 'metrics.json').exists() and not redo:
        return read_json(out_dir / 'metrics.json')
    coco = load_coco(split)
    img_dir = split_dir(split) / 'images'
    runner = load_runner(name)
    images = coco['images'][:ev['limit']] if ev.get('limit') else coco['images']
    # Detections are saved every few hundred images so a disconnect only loses the last batch
    part = out_dir / 'partial.pkl'
    state = {'dets': {}, 'times': [], 'seconds': 0.0}
    if part.exists() and not redo:
        with open(part, 'rb') as f:
            state = pickle.load(f)
        print(f'Resuming evaluation at image {len(state["dets"])}')
    dets, times = state['dets'], state['times']
    todo = [im for im in images if im['id'] not in dets]
    t_start = time.perf_counter()

    def save_partial():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = part.with_name('partial.pkl.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump({'dets': dets, 'times': times, 'seconds': state['seconds'] + time.perf_counter() - t_start}, f)
        os.replace(tmp, part)

    print(f'Evaluating {name} on {split}{" with SAHI" if sahi else ""} ({len(images)} images, {len(todo)} to go)')
    for i, im in enumerate(todo):
        img = read_rgb(img_dir / im['file_name'])
        t0 = time.perf_counter()
        if sahi:
            dets[im['id']], t = sahi_predict(runner, img, ev['conf'])
        else:
            out, t = runner.predict([img], ev['conf'])
            dets[im['id']] = out[0]
        # The first images of every session warm up the GPU and are left out of latency
        if i >= ev['warmup']:
            times.append({**t, 'total': (time.perf_counter() - t0) * 1e3})
        if (i + 1) % ev['save_every'] == 0:
            save_partial()
            print(f'  {len(dets)}/{len(images)}')
    eval_seconds = state['seconds'] + time.perf_counter() - t_start
    gts = {iid: g for iid, g in gt_by_image(coco).items() if iid in dets}
    m, per_class = coco_metrics(coco, dets)
    m.update(precision_recall_f1(gts, dets))
    meta = read_json(MODELS / f'{name}.json', {})
    times = times or [{'total': 0.0}]
    m.update({
        'experiment': name, 'family': runner.family, 'split': split, 'sahi': sahi, 'imgsz': runner.imgsz,
        'setup': meta.get('setup', 'fine-tune'), 'n_images': len(images), 'params': runner.params(),
        'gflops': runner.gflops(), 'gpu': device_name(runner.family), 'profile': PROFILE, 'evaluated': now(),
        'latency_ms': {k: float(np.mean([t.get(k, 0.0) for t in times])) for k in ('preprocess', 'inference', 'postprocess', 'total')},
        'eval_seconds': round(eval_seconds, 1), 'train_seconds': meta.get('train_seconds'),
        'train_gpu': meta.get('gpu'), 'epochs_trained': meta.get('epochs_trained', meta.get('epochs')),
        'peak_mem_gb': meta.get('peak_mem_gb'),
        'per_class': per_class, 'confusion': confusion_matrix(gts, dets),
    })
    m['samples'] = {str(i): [dets[i][0], dets[i][1], dets[i][2]] for i in sample_ids(split) if i in dets}
    write_json(out_dir / 'metrics.json', m)
    part.unlink(missing_ok=True)
    write_eval_report(m, out_dir)
    plot_confusion(np.array(m['confusion']), out_dir / 'confusion_matrix_normalized.png')
    log(f'{name} {split}{" sahi" if sahi else ""}: mAP50-95 {100 * m["map50_95"]:.2f}, mAP50 {100 * m["map50"]:.2f}, APs {100 * m["ap_small"]:.2f}')
    return m


def write_eval_report(m, out_dir):
    lat = m['latency_ms']
    flops = f'{m["gflops"]:.1f}B (at {m["imgsz"]} px)' if m.get('gflops') else 'n/a'
    post = 'NMS' if m['experiment'].startswith('yolo11') else 'post-process'
    lines = [f'### {m["experiment"]}', '',
             f'Evaluated on the VisDrone-DET **{m["split"]}** split ({m["n_images"]} images) with the shared SkyScout '
             f'evaluation code{" and SAHI tiled inference" if m["sahi"] else ""}.', '',
             '| Metric | Score (%) |', '|---|---|',
             f'| mAP@50 | {100 * m["map50"]:.2f} |', f'| mAP@50-95 | {100 * m["map50_95"]:.2f} |',
             f'| AP small (<32 px) | {100 * m["ap_small"]:.2f} |', f'| Precision | {100 * m["precision"]:.2f} |',
             f'| Recall | {100 * m["recall"]:.2f} |', f'| F1 Score | {100 * m["f1"]:.2f} |',
             f'| Parameters | {m["params"] / 1e6:.1f}M |', f'| FLOPs | {flops} |',
             f'| Latency | {lat["total"]:.1f} ms/img (inference {lat["inference"]:.1f}, {post} {lat["postprocess"]:.1f}) |',
             '', f'Training took {fmt_dur(m.get("train_seconds"))} on {m.get("train_gpu") or "?"} '
             f'({m.get("epochs_trained") or "?"} epochs). Evaluation took {fmt_dur(m.get("eval_seconds"))} on {m["gpu"]}.',
             '', '#### Per-class performance', '', '| Class | mAP@50 | mAP@50-95 | AP small |', '|---|---|---|---|']
    lines += [f'| {r["class"]} | {100 * r["ap50"]:.2f} | {100 * r["ap50_95"]:.2f} | {100 * r["ap_small"]:.2f} |' for r in m['per_class']]
    lines += ['', '![Confusion matrix](confusion_matrix_normalized.png)', '']
    write_text(out_dir / 'report.md', '\n'.join(lines))
    with open(out_dir / 'per_class.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=['class', 'ap50', 'ap50_95', 'ap_small'])
        wr.writeheader()
        wr.writerows(m['per_class'])


def benchmark_latency(redo=False):
    '''Re-time every saved model on this machine so all speeds in the report come from one GPU.'''
    ev = CFG['evaluation']
    path = RESULTS / 'latency.json'
    table = read_json(path, {})
    split = ev['report_split']
    coco = load_coco(split)
    files = [split_dir(split) / 'images' / im['file_name'] for im in coco['images'][:ev['warmup'] + ev['latency_images']]]
    sahi_names = set(map(resolve_name, CFG['sahi']['experiments']))
    for name in CFG['experiments']:
        if not model_path(name).exists():
            continue
        for sahi in (False, True) if name in sahi_names else (False,):
            key = name + ('+sahi' if sahi else '')
            dev = device_name(experiment(name)['family'])
            if key in table and table[key]['gpu'] == dev and not redo:
                continue
            runner, times = load_runner(name), []
            print(f'Timing {key} on {len(files) - ev["warmup"]} images')
            for i, p in enumerate(files):
                img = read_rgb(p)
                t0 = time.perf_counter()
                _, t = sahi_predict(runner, img, ev['conf']) if sahi else runner.predict([img], ev['conf'])
                if i >= ev['warmup']:
                    times.append({**t, 'total': (time.perf_counter() - t0) * 1e3})
            table[key] = {'gpu': dev, 'profile': PROFILE, 'measured': now(), 'n_images': len(times),
                          'latency_ms': {k: float(np.mean([t.get(k, 0.0) for t in times])) for k in ('preprocess', 'inference', 'postprocess', 'total')}}
            write_json(path, table)
        _RUNNERS.pop(name, None)
        free_gpu()
    log(f'latency table: {len(table)} entries in {rel(path)}')
    return table


# Plots and the final report (in the order the report shows them)

def _plt():
    import matplotlib
    if 'ipykernel' not in sys.modules:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'axes.edgecolor': GRID,
                         'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10, 'legend.frameon': False})
    return plt


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def plot_confusion(m, path):
    plt = _plt()
    norm = m / (m.sum(0, keepdims=True) + 1e-9)
    labels = NAMES + ['background']
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(np.where(norm < 0.005, np.nan, norm), cmap='Blues', vmin=0, vmax=max(norm.max(), 1e-3))
    for (r, c), v in np.ndenumerate(norm):
        if v >= 0.005:
            ax.text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if v > 0.5 else INK)
    ax.set_xticks(range(NC + 1), labels, rotation=90)
    ax.set_yticks(range(NC + 1), labels)
    ax.set_xlabel('True')
    ax.set_ylabel('Predicted')
    ax.set_title('Confusion Matrix Normalized')
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def draw_dets(img, boxes, scores, classes, conf=0.0):
    import cv2
    out = img.copy()
    t = max(1, round(max(img.shape[:2]) / 900))
    for b, s, c in zip(boxes, scores, classes):
        if s < conf:
            continue
        rgb = tuple(int(BOX_COLORS[c][i:i + 2], 16) for i in (1, 3, 5))
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), rgb, t)
    return out


def _bar(ax, labels, values, color, fmt='{:.1f}'):
    bars = ax.bar(labels, values, color=color, width=0.6, edgecolor=SURFACE, linewidth=2)
    for r, v in zip(bars, values):
        ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha='center', va='bottom', fontsize=8, color=INK2)
    return bars


def _family_color(m):
    order = ['yolo11', 'yolo26', 'dfine']
    return PALETTE[next(i for i, k in enumerate(order) if m['experiment'].startswith(k))]


def main_models(split=None):
    '''Baseline, newest YOLO and fine-tuned D-FINE (config report.main_models) that have results, as {name: label}.'''
    split = split or CFG['evaluation']['report_split']
    out = {}
    for name, label in CFG['report']['main_models'].items():
        name = resolve_name(name)
        # a longer run that is not finished yet falls back to the run it continues from
        chain = warm_chain(name) if name else []
        while name and not metrics_for(name, split):
            name = chain.pop() if chain else None
        if name:
            out[name] = label
    return out


def _grouped(ax, groups, series, fmt='{:.1f}'):
    '''Grouped bars: groups on x, one colored bar per series {label: values}.'''
    x, n = np.arange(len(groups)), len(series)
    width = 0.8 / max(n, 1)
    for j, (label, vals) in enumerate(series.items()):
        bars = ax.bar(x + (j - (n - 1) / 2) * width, vals, width, color=PALETTE[j], edgecolor=SURFACE, linewidth=2, label=label)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xticks(x, groups)
    # headroom so the one-row legend never covers a bar label
    ax.set_ylim(0, 1.2 * max(max(v) for v in series.values()))
    ax.legend(loc='upper left', ncol=n, frameon=False, fontsize=8)


def plot_main_metrics():
    split = CFG['evaluation']['report_split']
    mm = main_models(split)
    if len(mm) < 2:
        return None
    plt = _plt()
    keys = [('map50', 'mAP@50'), ('map50_95', 'mAP@50-95'), ('ap_small', 'AP small'), ('precision', 'Precision'),
            ('recall', 'Recall'), ('f1', 'F1')]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    _grouped(ax, [k[1] for k in keys], {lab: [100 * metrics_for(n, split)[k] for k, _ in keys] for n, lab in mm.items()})
    ax.set_ylabel('Score (%)')
    ax.set_title(f'Baseline vs newest YOLO vs fine-tuned D-FINE ({split} split)', loc='left')
    return _save(fig, PLOTS / 'main_metrics.png')


def plot_costs(rows):
    '''Computation cost of the main models: parameters, GFLOPs, latency and training time.'''
    split = CFG['evaluation']['report_split']
    mm = main_models(split)
    by_name = {m['experiment']: m for m in rows if not m['sahi']}
    mm = {n: lab for n, lab in mm.items() if n in by_name}
    if len(mm) < 2:
        return None
    plt = _plt()
    panels = [('Parameters (M)', lambda m: m['params'] / 1e6), ('GFLOPs per image', lambda m: m.get('gflops') or 0),
              ('Latency (ms per image)', lambda m: m['latency_ms']['total']),
              ('Training time (h)', lambda m: (m.get('train_seconds') or 0) / 3600)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, (title, fn) in zip(axes, panels):
        vals = [fn(by_name[n]) for n in mm]
        bars = ax.bar(range(len(mm)), vals, color=PALETTE[:len(mm)], edgecolor=SURFACE, linewidth=2, width=0.6)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=INK2)
        ax.set_xticks(range(len(mm)), [n.split('_')[0] for n in mm])
        ax.set_title(title, loc='left', fontsize=10)
    gpus = sorted({by_name[n]['gpu'] for n in mm})
    warm = [n for n in mm if warm_chain(n)]
    extra = f'; {", ".join(n.split("_")[0] for n in warm)} train time includes its setup run' if warm else ''
    fig.suptitle(f'Computation cost (latency on {", ".join(gpus)}, batch 1{extra})', x=0.02, ha='left')
    return _save(fig, PLOTS / 'compute_cost.png')


def plot_per_class():
    split = CFG['evaluation']['report_split']
    mm = main_models(split)
    if len(mm) < 2:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 4.2))
    _grouped(ax, NAMES, {lab: [100 * r['ap50'] for r in metrics_for(n, split)['per_class']] for n, lab in mm.items()}, fmt='{:.0f}')
    ax.set_ylabel('AP@50 (%)')
    ax.set_title('Per-class AP@50', loc='left')
    ax.tick_params(axis='x', rotation=20)
    return _save(fig, PLOTS / 'per_class_ap50.png')


def plot_map_vs_latency(rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    seen = set()
    # Data-efficiency runs have their own plot
    for m in [r for r in rows if 'fraction' not in CFG['experiments'][r['experiment']]]:
        fam = m['experiment'].split('_')[0]
        ax.scatter(m['latency_ms']['total'], 100 * m['map50_95'], s=64, color=_family_color(m), edgecolor=SURFACE,
                   linewidth=2, marker='s' if m['sahi'] else 'o', label=None if fam in seen else fam, zorder=3)
        seen.add(fam)
        ax.annotate(m['experiment'] + (' +SAHI' if m['sahi'] else ''), (m['latency_ms']['total'], 100 * m['map50_95']),
                    xytext=(5, 4), textcoords='offset points', fontsize=7, color=INK2)
    ax.set_xlabel('Latency per image (ms, lower is better)')
    ax.set_ylabel('mAP@50-95 (%)')
    ax.set_title('Accuracy vs speed (squares = SAHI)', loc='left')
    ax.legend(loc='best')
    return _save(fig, PLOTS / 'map_vs_latency.png')


def plot_training_curves():
    '''Val mAP per epoch for YOLO and train/val loss per epoch for D-FINE, read from runs/.'''
    import pandas as pd
    yolo = {n: RUNS / n / 'results.csv' for n in CFG['experiments'] if experiment(n)['family'] == 'yolo'}
    yolo = {n: p for n, p in yolo.items() if has_rows(p) and 'fraction' not in CFG['experiments'][n]}
    dfine = {n: RUNS / n / 'history.csv' for n in CFG['experiments'] if experiment(n)['family'] == 'dfine'}
    dfine = {n: p for n, p in dfine.items() if has_rows(p) and 'fraction' not in CFG['experiments'][n]}
    if not yolo and not dfine:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for j, (n, p) in enumerate(yolo.items()):
        d = pd.read_csv(p)
        d.columns = [c.strip() for c in d.columns]
        axes[0].plot(d['epoch'], 100 * d['metrics/mAP50-95(B)'], color=PALETTE[j], linewidth=2, label=n)
    axes[0].set_title('Val mAP@50-95 per epoch (%)', loc='left')
    axes[0].set_xlabel('Epoch')
    for j, (n, p) in enumerate(dfine.items()):
        d = pd.read_csv(p).drop_duplicates('epoch', keep='last')
        # a warm-started run is drawn after the epochs of every run it continues from
        start = sum(len(pd.read_csv(dfine[b]).drop_duplicates('epoch')) for b in warm_chain(n) if b in dfine)
        ep = d['epoch'] + 1 + start
        if 'val_map50_95' in d:
            axes[0].plot(ep, 100 * d['val_map50_95'], color=PALETTE[len(yolo) + j], linewidth=2, label=n)
        axes[1].plot(ep, d['loss'], color=PALETTE[j], linewidth=2, label=f'{n} train')
        if 'val_loss' in d:
            axes[1].plot(ep, d['val_loss'], color=PALETTE[j], linewidth=2, linestyle='--', label=f'{n} val')
    axes[1].set_title('D-FINE loss per epoch (dashed = val)', loc='left')
    axes[1].set_xlabel('Epoch')
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=7)
    return _save(fig, PLOTS / 'training_curves.png')


def has_rows(path):
    '''True if a training log csv has at least one epoch (a run that just started has an empty file).'''
    return Path(path).exists() and len(Path(path).read_text().strip().splitlines()) > 1


def train_images(name):
    '''Training images per epoch of a run (share of the training set).'''
    try:
        return round(len(load_coco('train')['images']) * CFG['experiments'][name].get('fraction', 1.0))
    except Exception:
        return None


def epoch_table(name):
    '''Per-epoch stats of one run from runs/: val scores, epoch time without breaks, cumulative hours and compute.
    Epochs, hours and compute continue from the runs it was warm-started from.'''
    import pandas as pd
    e, split = experiment(name), CFG['evaluation']['report_split']
    m = metrics_for(name, split) or metrics_for(name, 'val') or {}
    gflops, imgs = m.get('gflops'), train_images(name)
    if e['family'] == 'yolo':
        p = RUNS / name / 'results.csv'
        if not has_rows(p):
            return None
        d = pd.read_csv(p)
        d.columns = [c.strip() for c in d.columns]
        t = RUNS / name / 'epoch_times.csv'
        if t.exists():
            sec = pd.read_csv(t).drop_duplicates('epoch', keep='last').set_index('epoch')['epoch_time_s'].reindex(d['epoch']).to_numpy()
        else:
            # results.csv time is cumulative and includes breaks: take the recorded break time off the longest epochs
            sec = np.diff(np.concatenate([[0.0], d['time'].to_numpy()]))
            left, med = float(step_status(f'train_{name}').get('cooldown_s') or 0), float(np.median(sec))
            for i in np.argsort(-sec):
                if left <= 0 or sec[i] < 1.5 * med:
                    break
                cut = min(sec[i] - med, left)
                sec[i], left = sec[i] - cut, left - cut
        out = pd.DataFrame({'epoch': d['epoch'], 'val_map50_95': 100 * d['metrics/mAP50-95(B)'],
                            'val_map50': 100 * d['metrics/mAP50(B)'], 'epoch_s': sec})
    else:
        p = RUNS / name / 'history.csv'
        if not has_rows(p):
            return None
        d = pd.read_csv(p).drop_duplicates('epoch', keep='last')
        sec = d['epoch_time_s'] + (d['val_map_time_s'].fillna(0) if 'val_map_time_s' in d else 0)
        out = pd.DataFrame({'epoch': d['epoch'] + 1, 'epoch_s': sec.to_numpy()})
        for k in ('val_map50_95', 'val_map50', 'val_ap_small'):
            out[k] = 100 * d[k].to_numpy() if k in d else np.nan
        out['loss'], out['val_loss'] = d['loss'].to_numpy(), d['val_loss'].to_numpy() if 'val_loss' in d else np.nan
        if 'peak_mem_gb' in d:
            out['peak_mem_gb'] = d['peak_mem_gb'].to_numpy()
    # start after the runs this one continues from
    base = [metrics_for(b, split) or {} for b in warm_chain(name)]
    ep0 = sum(int(b.get('epochs_trained') or 0) for b in base)
    h0 = sum((b.get('train_seconds') or 0) for b in base) / 3600
    out['epoch'] = out['epoch'] + ep0
    out['epoch_min'] = out['epoch_s'] / 60
    out['train_h'] = h0 + out['epoch_s'].cumsum() / 3600
    if gflops and imgs:
        # forward + backward is about 3x the forward FLOPs per training image (validation not counted)
        per_epoch = 3 * gflops * imgs / 1e6
        out['train_pflops'] = per_epoch * out['epoch']
        out['tflops_effective'] = per_epoch * 1e3 / out['epoch_s']
    out['gain'] = out['val_map50_95'].diff()
    return out.drop(columns='epoch_s').round(3)


def write_epoch_tables():
    '''results/epochs/<exp>.csv for every run with a training log, and a summary table.'''
    split, rows = CFG['evaluation']['report_split'], []
    for name in CFG['experiments']:
        d = epoch_table(name)
        if d is None or d.empty:
            continue
        (RESULTS / 'epochs').mkdir(parents=True, exist_ok=True)
        d.to_csv(RESULTS / 'epochs' / f'{name}.csv', index=False)
        v = d['val_map50_95'].dropna()
        last10 = v.iloc[-1] - v.iloc[-11] if len(v) > 10 else None
        best = int(d.loc[v.idxmax(), 'epoch']) if len(v) else None
        cool = sum(float(step_status(f'train_{n}').get('cooldown_s') or 0) for n in warm_chain(name) + [name])
        rows.append([name, f'{int(d["epoch"].iloc[0])}-{int(d["epoch"].iloc[-1])}',
                     f'{v.iloc[0]:.2f}' if len(v) else '-', f'{v.max():.2f} (epoch {best})' if len(v) else '-',
                     f'{last10:+.2f}' if last10 is not None else '-', f'{d["epoch_min"].mean():.1f}',
                     f'{d["train_h"].iloc[-1]:.2f}', f'{cool / 3600:.2f}',
                     f'{d["train_pflops"].iloc[-1]:.0f}' if 'train_pflops' in d else '-',
                     f'{d["tflops_effective"].median():.2f}' if 'tflops_effective' in d else '-',
                     f'{d["peak_mem_gb"].max():.2f}' if 'peak_mem_gb' in d and d['peak_mem_gb'].notna().any() else '-'])
    head = ['Run', 'Epochs logged', 'First val mAP@50-95', 'Best val mAP@50-95', 'Gain over last 10 epochs',
            'Min per epoch', 'Train time (h, no breaks)', 'Breaks (h)', 'Train compute (PFLOPs, est.)', 'Effective TFLOPS',
            'Peak memory (GB)']
    return head, rows


def plot_training_progress():
    '''Val mAP@50-95 of the main models by epoch, training hours and training compute, plus the gain per epoch.'''
    split = CFG['evaluation']['report_split']
    tabs = {n: epoch_table(n) for n in main_models(split)}
    tabs = {n: d for n, d in tabs.items() if d is not None and d['val_map50_95'].notna().any()}
    if not tabs:
        return None
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.subplots_adjust(hspace=0.35, top=0.9)
    panels = [('epoch', 'Epoch'), ('train_h', 'Training hours (no breaks)'), ('train_pflops', 'Training compute (PFLOPs, est.)')]
    for n, d in tabs.items():
        color, label = _family_color({'experiment': n}), main_models(split)[n]
        d = d.dropna(subset=['val_map50_95'])
        # D-FINE runs it continues from only have their final val score: drawn as points
        anchors = []
        for b in warm_chain(n):
            mb, tb = metrics_for(b, 'val'), epoch_table(b)
            if mb:
                ep = int(sum(int((metrics_for(c, split) or {}).get('epochs_trained') or 0) for c in warm_chain(b) + [b]))
                h = sum(((metrics_for(c, split) or {}).get('train_seconds') or 0) for c in warm_chain(b) + [b]) / 3600
                pf = 3 * (mb.get('gflops') or 0) * (train_images(b) or 0) / 1e6 * ep
                anchors.append({'epoch': ep, 'train_h': h, 'train_pflops': pf, 'val_map50_95': 100 * mb['map50_95']})
        for ax, (key, xlabel) in zip(axes.flat, panels):
            if key not in d:
                continue
            ax.plot(d[key], d['val_map50_95'], color=color, linewidth=2, label=label)
            if anchors:
                ax.plot([a[key] for a in anchors], [a['val_map50_95'] for a in anchors], color=color, linestyle='--',
                        marker='o', markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Val mAP@50-95 (%)')
        g = d['val_map50_95'].diff().rolling(3, min_periods=1).mean()
        axes[1, 1].plot(d['epoch'], g, color=color, linewidth=2, label=label)
    axes[1, 1].axhline(0, color=MUTED, linewidth=1)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Change per epoch (points, 3-epoch average)')
    titles = ['Val mAP by epoch', 'Val mAP by training time', 'Val mAP by training compute', 'Improvement per epoch']
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t, loc='left', fontsize=10)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle('Training progress (dots = final val score of the runs D-FINE continues from; YOLO val from Ultralytics, '
                 'D-FINE from our evaluator)', x=0.02, ha='left', fontsize=10)
    return _save(fig, PLOTS / 'training_progress.png')


def plot_setups():
    names = [n for n in CFG['dfine_setup_compare'] if metrics_for(n, 'val')]
    if not names:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, split, color in zip(axes, ('val', 'test'), PALETTE[:2]):
        vals = [100 * (metrics_for(n, split) or {}).get('map50_95', 0) for n in names]
        _bar(ax, [experiment(n)['setup'] for n in names], vals, color)
        ax.set_title(f'{split} mAP@50-95 (%)', loc='left')
    fig.suptitle('D-FINE fine-tuning setups', x=0.02, ha='left')
    return _save(fig, PLOTS / 'dfine_setups.png')


def plot_input_size():
    split = CFG['evaluation']['report_split']
    pairs = [(resolve_name(a), resolve_name(b)) for a, b in CFG['report']['input_size_pairs']]
    pairs = [(a, b) for a, b in pairs if a and metrics_for(a, split) and metrics_for(b, split)]
    if not pairs:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(pairs))
    for j, (label, color) in enumerate([('640', PALETTE[0]), ('1024', PALETTE[1])]):
        vals = [100 * metrics_for(p[j], split)['ap_small'] for p in pairs]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.36, color=color, edgecolor=SURFACE, linewidth=2, label=f'{label} px')
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=INK2)
    ax.set_xticks(x, [a.rsplit('_', 1)[0] for a, _ in pairs])
    ax.set_ylabel('AP small (%)')
    ax.set_title('Input size 640 vs 1024', loc='left')
    ax.legend()
    return _save(fig, PLOTS / 'input_size.png')


def plot_sahi():
    split = CFG['evaluation']['report_split']
    names = [n for n in map(resolve_name, CFG['sahi']['experiments']) if n and metrics_for(n, split, True)]
    if not names:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ('map50_95', 'ap_small'), ('mAP@50-95 (%)', 'AP small (%)')):
        x = np.arange(len(names))
        for j, (sahi, label) in enumerate([(False, 'full image'), (True, 'SAHI tiles')]):
            vals = [100 * metrics_for(n, split, sahi)[key] for n in names]
            bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.36, color=PALETTE[j], edgecolor=SURFACE, linewidth=2, label=label)
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=INK2)
        ax.set_xticks(x, names, rotation=15)
        ax.set_title(title, loc='left')
        ax.set_ylim(0, 1.2 * ax.get_ylim()[1])
        ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8)
    return _save(fig, PLOTS / 'sahi.png')


def plot_data_efficiency():
    '''Score vs share of the training set, one line per family, plus the share of each family's full-data score.'''
    split = CFG['evaluation']['report_split']
    lines = {}
    for label, runs in CFG['report']['data_efficiency'].items():
        pts = sorted((int(k), metrics_for(resolve_name(v), split) if resolve_name(v) else None, resolve_name(v)) for k, v in runs.items())
        pts = [(k, m, n) for k, m, n in pts if m]
        if len(pts) >= 2:
            lines[label] = pts
    if not lines:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for label, pts in lines.items():
        color = _family_color({'experiment': pts[-1][2]})
        full = pts[-1][1] if pts[-1][0] == 100 else None
        panels = [('map50_95', 1.0), ('ap_small', 1.0), ('map50_95', 'rel')]
        for ax, (key, mode) in zip(axes, panels):
            if mode == 'rel' and not full:
                continue
            ys = [100 * m[key] / (full[key] if mode == 'rel' else 1.0) for _, m, _ in pts]
            xs = [k for k, _, _ in pts]
            ax.plot(xs, ys, color=color, linewidth=2, marker='o', markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=label)
            ax.annotate(f'{ys[0]:.1f}', (xs[0], ys[0]), xytext=(6, -10), textcoords='offset points', fontsize=8, color=INK2)
            ax.annotate(f'{ys[-1]:.1f}', (xs[-1], ys[-1]), xytext=(6, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
    titles = ['mAP@50-95 (%)', 'AP small (%)', 'mAP@50-95 as % of the full-data run']
    for ax, title in zip(axes, titles):
        ax.set_xticks([25, 50, 100], ['25%', '50%', '100%'])
        ax.set_xlabel('Share of the training set')
        ax.set_title(title, loc='left')
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle('Data efficiency (same random images for every model, same epochs as each full-data run)', x=0.02, ha='left')
    return _save(fig, PLOTS / 'data_efficiency.png')


def dense_crop(boxes, h, w, frac=0.4):
    '''Window (x1, y1, x2, y2) covering frac of each side with the most box centers in it.'''
    cw, ch = int(w * frac), int(h * frac)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    best, win = -1, (0, 0, cw, ch)
    for y in np.linspace(0, h - ch, 6).astype(int):
        for x in np.linspace(0, w - cw, 6).astype(int):
            n = int(((cx >= x) & (cx < x + cw) & (cy >= y) & (cy < y + ch)).sum())
            if n > best:
                best, win = n, (x, y, x + cw, y + ch)
    return win


def plot_quality(split=None):
    '''Zoomed crops of dense test images: ground truth next to each main model, with object counts.'''
    split = split or CFG['evaluation']['report_split']
    mm = main_models(split)
    ids = sample_ids(split)[:2]
    if not mm or not ids:
        return None
    plt = _plt()
    coco = load_coco(split)
    files = {im['id']: im['file_name'] for im in coco['images']}
    gts = gt_by_image(coco)
    # each model at its own best-F1 confidence: score scales differ (D-FINE scores run higher than YOLO)
    confs = {n: best_conf(n, split) for n in mm}
    first = next(im for im in coco['images'] if im['id'] == ids[0])
    row_h = 4.2 * first['height'] / first['width'] + 0.5
    fig, axes = plt.subplots(len(ids), len(mm) + 1, figsize=(4.2 * (len(mm) + 1), row_h * len(ids) + 0.4), squeeze=False)
    for r, iid in enumerate(ids):
        img = read_rgb(split_dir(split) / 'images' / files[iid])
        gb, gc = gts[iid]
        x1, y1, x2, y2 = dense_crop(gb, *img.shape[:2])

        def inside(b):
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            return (cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)

        panels = [(f'ground truth: {int(inside(gb).sum())} objects', draw_dets(img, gb, np.ones(len(gc)), gc))]
        for n, lab in mm.items():
            d = metrics_for(n, split)['samples'].get(str(iid))
            if d:
                b, s, c = np.array(d[0]).reshape(-1, 4), np.array(d[1]), np.array(d[2], int)
                keep = s >= confs[n]
                panels.append((f'{lab}: {int(inside(b[keep]).sum())} found (conf {confs[n]:.2f})',
                               draw_dets(img, b[keep], s[keep], c[keep])))
        for c, ax in enumerate(axes[r]):
            ax.axis('off')
            if c < len(panels):
                ax.imshow(panels[c][1][y1:y2, x1:x2])
                ax.set_title(panels[c][0], fontsize=9)
    fig.suptitle('Zoomed view of dense test images (each model at its best-F1 confidence, box color = class)', x=0.02, ha='left')
    return _save(fig, PLOTS / 'quality_zoom.png')


def plot_samples(split):
    names = list(main_models(split)) or [n for n in CFG['experiments'] if metrics_for(n, split)][:3]
    ids = sample_ids(split)
    if not names or not ids:
        return None
    plt = _plt()
    coco = load_coco(split)
    files = {im['id']: im['file_name'] for im in coco['images']}
    gts = gt_by_image(coco)
    fig, axes = plt.subplots(len(ids), len(names) + 1, figsize=(4 * (len(names) + 1), 3 * len(ids)), squeeze=False)
    for r, iid in enumerate(ids):
        img = read_rgb(split_dir(split) / 'images' / files[iid])
        gb, gc = gts[iid]
        panels = [('ground truth', draw_dets(img, gb, np.ones(len(gc)), gc))]
        for n in names:
            d = metrics_for(n, split)['samples'].get(str(iid))
            if d:
                panels.append((f'{n} (conf {best_conf(n):.2f})',
                               draw_dets(img, np.array(d[0]).reshape(-1, 4), np.array(d[1]), np.array(d[2], int), best_conf(n))))
        for c, ax in enumerate(axes[r]):
            ax.axis('off')
            if c < len(panels):
                ax.imshow(panels[c][1])
                if r == 0:
                    ax.set_title(panels[c][0], fontsize=10)
    fig.suptitle('Sample predictions (each model at its best-F1 confidence)', x=0.02, ha='left')
    return _save(fig, PLOTS / 'sample_predictions.png')


COST_NOTE = ('Weights = parameters x 4 bytes (FP32). FPS = 1000 / latency at batch 1. Epochs and train time include '
             'the runs a warm-started run continues from; min per epoch and images/s use only its own epochs. Time per epoch '
             'includes validation, cooldown breaks excluded. Images/s = training images x epochs / train time. Peak memory = largest '
             'GPU memory allocated while training (newer runs only). Train times from different GPUs are not directly comparable.')


PROGRESS_NOTE = ('From the training logs in runs/ (per-epoch tables in results/epochs/). Epochs, hours and compute include '
                 'the runs a warm-started run continues from. Times exclude cooldown breaks. Train compute = 3 x forward '
                 'GFLOPs x training images x epochs (forward + backward, validation not counted); effective TFLOPS = that '
                 'compute per epoch / epoch time, a rough measure of how busy training kept the GPU.')


def cost_table(rows, order):
    '''Inference and training cost of every model (non-SAHI rows, SAHI only adds its latency).'''
    try:
        n_train = len(load_coco('train')['images'])
    except Exception:
        n_train = None
    sahi_lat = {m['experiment']: m['latency_ms']['total'] for m in rows if m['sahi']}
    head = ['Model', 'Params (M)', 'Weights (MB)', 'GFLOPs', 'Latency (ms)', 'FPS', 'SAHI latency (ms)', 'Train images',
            'Epochs', 'Train time (h)', 'Min per epoch', 'Train images/s', 'Train compute (PFLOPs, est.)',
            'Peak train memory (GB)', 'Train GPU']
    out = []
    for m in sorted((r for r in rows if not r['sahi']), key=lambda r: order.index(r['experiment'])):
        lat, secs, ep = m['latency_ms']['total'], m.get('own_seconds'), m.get('own_epochs')
        imgs = round(n_train * CFG['experiments'][m['experiment']].get('fraction', 1.0)) if n_train else None
        ep_n = int(ep) if str(ep).isdigit() else None
        all_ep = sum(int(x) for x in str(m.get('epochs_trained') or 0).split('+') if x.isdigit())
        pf = 3 * m['gflops'] * imgs * all_ep / 1e6 if m.get('gflops') and imgs else None
        out.append([m['experiment'], f'{m["params"] / 1e6:.1f}', f'{m["params"] * 4 / 1e6:.0f}',
                    f'{m["gflops"]:.1f}' if m.get('gflops') else 'n/a', f'{lat:.1f}', f'{1000 / lat:.1f}' if lat else '-',
                    f'{sahi_lat[m["experiment"]]:.1f}' if m['experiment'] in sahi_lat else '-', imgs or '-',
                    m.get('epochs_trained') or '-', f'{(m.get("train_seconds") or 0) / 3600:.2f}' if secs else '-',
                    f'{secs / ep_n / 60:.1f}' if secs and ep_n else '-',
                    f'{imgs * ep_n / secs:.1f}' if secs and ep_n and imgs else '-', f'{pf:.0f}' if pf else '-',
                    m.get('peak_mem_gb') or '-', m.get('train_gpu') or '-'])
    return head, out


def make_report():
    '''Comparison table and plots from every saved metrics.json. Safe to run at any time.'''
    plt = _plt()
    split = CFG['evaluation']['report_split']
    lat = read_json(RESULTS / 'latency.json', {})
    rows = []
    for name in CFG['experiments']:
        for sahi in (False, True):
            m = metrics_for(name, split, sahi)
            if m:
                # Prefer latency re-measured on one shared GPU (python skyscout.py latency)
                entry = lat.get(name + ('+sahi' if sahi else ''))
                if entry:
                    m['latency_ms'], m['gpu'] = entry['latency_ms'], entry['gpu']
                # A warm-started run also owns the epochs and train time of every run it continued from
                m['own_seconds'], m['own_epochs'] = m.get('train_seconds'), m.get('epochs_trained')
                tot = chain_totals(name, split) if warm_chain(name) else None
                if tot:
                    m['train_seconds'], m['epochs_trained'] = tot['train_seconds'], tot['epochs']
                rows.append(m)
    if not rows:
        print('No evaluated models yet. Recommended: run an experiment first')
        return None
    head = ['Model', 'Setup', 'Input', 'mAP@50', 'mAP@50-95', 'APs', 'Precision', 'Recall', 'F1',
            'Params (M)', 'GFLOPs', 'Latency (ms)', 'NMS/post (ms)', 'Epochs', 'Train time (h)', 'Train GPU']
    table = []
    # config order everywhere (YOLO11s, YOLO26s, D-FINE ...), SAHI row right after its model
    order = list(CFG['experiments'])
    for m in sorted(rows, key=lambda r: (order.index(r['experiment']), r['sahi'])):
        ts = m.get('train_seconds')
        table.append([m['experiment'] + (' + SAHI' if m['sahi'] else ''), m['setup'], m['imgsz'],
                      f'{100 * m["map50"]:.2f}', f'{100 * m["map50_95"]:.2f}', f'{100 * m["ap_small"]:.2f}',
                      f'{100 * m["precision"]:.2f}', f'{100 * m["recall"]:.2f}', f'{100 * m["f1"]:.2f}',
                      f'{m["params"] / 1e6:.1f}', f'{m["gflops"]:.1f}' if m.get('gflops') else 'n/a',
                      f'{m["latency_ms"]["total"]:.1f}', f'{m["latency_ms"]["postprocess"]:.1f}',
                      m.get('epochs_trained') or '-', f'{ts / 3600:.2f}' if ts else '-', m.get('train_gpu') or '-'])
    md = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in table]
    with open(RESULTS / 'comparison.csv', 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([head] + table)
    cost_head, cost = cost_table(rows, order)
    cost_md = ['| ' + ' | '.join(cost_head) + ' |', '|' + '---|' * len(cost_head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in cost]
    with open(RESULTS / 'compute_cost.csv', 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([cost_head] + cost)
    gpus = sorted({m['gpu'] for m in rows})
    note = '' if len(gpus) == 1 else (' Recommended: run `python skyscout.py latency` on one machine so every '
                                      'latency comes from the same GPU.')
    prog_head, prog = write_epoch_tables()
    prog_md = ['| ' + ' | '.join(prog_head) + ' |', '|' + '---|' * len(prog_head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in prog]
    with open(RESULTS / 'training_progress.csv', 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([prog_head] + prog)
    figs = [p for p in (plot_main_metrics(), plot_costs(rows), plot_per_class(), plot_map_vs_latency(rows),
                        plot_training_curves(), plot_training_progress(), plot_setups(), plot_input_size(), plot_sahi(), plot_data_efficiency(),
                        plot_quality(split), plot_samples(split)) if p]
    text = (f'### SkyScout results\n\nAll models scored on the VisDrone-DET **{split}** split with the same evaluation code. '
            f'Latency measured with batch 1 on: {", ".join(gpus)}.{note} Train time is wall time summed over all sessions, '
            f'so it depends on the machine each run used. Runs that continue from another run (like the long D-FINE run) '
            f'show epochs as setup + extra, and their train time includes the setup run.\n\n#### Comparison\n\n' + '\n'.join(md) + '\n\n'
            + '#### Computation cost\n\n' + COST_NOTE + '\n\n' + '\n'.join(cost_md) + '\n\n'
            + '#### Training progress\n\n' + PROGRESS_NOTE + '\n\n' + '\n'.join(prog_md) + '\n\n'
            + ''.join(f'![{p.stem}](plots/{p.name})\n\n' for p in figs)
            + '#### Per-model details\n\n' + ''.join(f'- [{m["experiment"]}{" + SAHI" if m["sahi"] else ""}]'
                                                   f'({rel(eval_dir(m["experiment"], split, m["sahi"]) / "report.md")[len("results/"):]})\n' for m in rows))
    write_text(RESULTS / 'comparison.md', text)
    write_status()
    print(f'Report written to {rel(RESULTS / "comparison.md")}')
    return text


# Pipeline

def experiment_done(name):
    return is_done(f'train_{name}') and all(is_done(f'eval_{name}_{s}') for s in CFG['evaluation']['splits'])


def run_experiment(name, redo=False, anywhere=False):
    '''Train (or resume), then evaluate on every split in config. Each part is recorded.'''
    e = experiment(name)
    if not allowed_here(e) and not anywhere:
        print(f'Recommended: run {name} on {", ".join(e["run_on"])} (this machine is {PROFILE}). Use anywhere=True to override')
        return None
    run_step(f'train_{name}', train, name, redo=redo)
    out = {}
    for split in CFG['evaluation']['splits']:
        run_step(f'eval_{name}_{split}', evaluate, name, split, redo=redo)
        out[split] = metrics_for(name, split)
    return out


def run_sahi(redo=False):
    split = CFG['evaluation']['report_split']
    for name in map(resolve_name, CFG['sahi']['experiments']):
        if name and model_path(name).exists():
            run_step(f'sahi_{name}', evaluate, name, split, sahi=True, redo=redo)


def run_child(*args):
    '''Run one CLI command in a fresh Python process so TensorFlow and PyTorch never share GPU memory.'''
    cmd = [sys.executable, str(ROOT / 'skyscout.py'), *args]
    env = {**os.environ, 'SKYSCOUT_PROFILE': PROFILE, 'PYTHONUNBUFFERED': '1'}
    code = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    if code != 0:
        log(f'{" ".join(args)} stopped with exit code {code}, see results/STATUS.md')
    return code == 0


def run_all(isolate=None):
    '''Everything this machine is allowed to run, in config order. Re-run after any interruption.'''
    isolate = 'ipykernel' not in sys.modules if isolate is None else isolate
    t0 = time.perf_counter()
    log(f'run_all started on {PROFILE} ({gpu_name()})')
    prepare_dataset()
    if not (RESULTS / 'dataset_summary.md').exists():
        dataset_summary()
    failed = []
    for name, e in CFG['experiments'].items():
        if experiment_done(name):
            continue
        if not allowed_here(e):
            print(f'Recommended: run {name} on {", ".join(e["run_on"])}')
            continue
        if e.get('setup') == 'best' and best_dfine() is None:
            print(f'Skip {name}: the D-FINE setups are not all evaluated yet')
            continue
        if isolate:
            ok = run_child('run', name)
            if not ok:
                # one retry from the last checkpoint, for one-off GPU driver errors
                log(f'{name}: retrying once from the last checkpoint')
                ok = run_child('run', name)
        else:
            try:
                run_experiment(name)
                ok = True
            except Exception as ex:
                print(f'{name} failed: {type(ex).__name__}: {ex}')
                ok = False
        if not ok:
            failed.append(name)
    if isolate:
        run_child('sahi')
        run_child('latency')
    else:
        run_sahi()
        benchmark_latency()
    make_report()
    show_status()
    log(f'run_all finished in {fmt_dur(time.perf_counter() - t0)}' + (f', failed: {", ".join(failed)}' if failed else ''))


# Side-by-side comparison figures

def compare_ids(split=None):
    '''Busy test images for side-by-side figures: one per scene sequence, picked with the fixed seed.'''
    split = split or CFG['evaluation']['report_split']
    coco, rc = load_coco(split), CFG['report']
    counts = defaultdict(int)
    for a in coco['annotations']:
        counts[a['image_id']] += 1
    best = {}
    for im in coco['images']:
        seq, n = im['file_name'].split('_')[0], counts[im['id']]
        if n >= rc['compare_min_objects'] and n > best.get(seq, (0, 0))[1]:
            best[seq] = (im['id'], n)
    ids = sorted(i for i, _ in best.values())
    rng = np.random.default_rng(CFG['seed'])
    return sorted(rng.choice(ids, min(rc['compare_images'], len(ids)), replace=False).tolist())


def make_comparisons(split=None):
    '''Side-by-side figures of the main models on the same test images (run live), saved to results/compare/.'''
    split = split or CFG['evaluation']['report_split']
    mm, ids = main_models(split), compare_ids(split)
    if len(mm) < 2 or not ids:
        print('Recommended: evaluate the main models first')
        return []
    coco = load_coco(split)
    info = {im['id']: im for im in coco['images']}
    gts = gt_by_image(coco)
    imgs = {i: read_rgb(split_dir(split) / 'images' / info[i]['file_name']) for i in ids}
    dets = {}
    # one model at a time, freed after use so only one is in GPU memory
    for n in mm:
        runner, conf = load_runner(n), best_conf(n, split)
        for i in ids:
            dets[n, i, False] = runner.predict([imgs[i]], conf)[0][0]
            dets[n, i, True] = sahi_predict(runner, imgs[i], conf)[0]
        _RUNNERS.pop(n, None)
        free_gpu()
    plt = _plt()
    out = []

    def panels(i, sahi=False):
        gb, gc = gts[i]
        ps = [(f'ground truth: {len(gb)} objects', draw_dets(imgs[i], gb, np.ones(len(gc)), gc), gb)]
        for n, lab in mm.items():
            b, s, c = dets[n, i, sahi]
            ps.append((f'{lab}: {len(b)} found', draw_dets(imgs[i], b, s, c), b))
        return ps

    def zoom_title(title, boxes, win):
        x1, y1, x2, y2 = win
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        k = int(((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)).sum())
        return title.split(':')[0] + f': {k} in this crop'

    confs = ', '.join(f'{lab.split(" ")[0]} {best_conf(n, split):.2f}' for n, lab in mm.items())
    for k, i in enumerate(ids, 1):
        h, w = imgs[i].shape[:2]
        win = dense_crop(gts[i][0], h, w)
        ps = panels(i)
        cols, ph = len(ps), 4.6 * h / w
        fig, axes = plt.subplots(2, cols, figsize=(4.6 * cols, 2 * ph + 1.2), squeeze=False)
        for c, (title, im, boxes) in enumerate(ps):
            axes[0, c].imshow(im)
            axes[0, c].set_title(title, fontsize=10)
            x1, y1, x2, y2 = win
            axes[1, c].imshow(im[y1:y2, x1:x2])
            axes[1, c].set_title(zoom_title(title, boxes, win), fontsize=9, color=INK2)
            for r in (0, 1):
                axes[r, c].axis('off')
        fig.suptitle(f'{info[i]["file_name"]}: full image (top) and zoomed busy area (bottom). Confidence: {confs}',
                     x=0.01, ha='left', fontsize=11)
        out.append(_save(fig, COMPARE / f'compare_{k}.png'))
        # SAHI on vs off for each model, zoomed crop only
        fig, axes = plt.subplots(len(mm), 2, figsize=(10, len(mm) * 5 * (win[3] - win[1]) / (win[2] - win[0]) + 1), squeeze=False)
        for r, (n, lab) in enumerate(mm.items()):
            for c, sahi in enumerate((False, True)):
                b, s, cl = dets[n, i, sahi]
                x1, y1, x2, y2 = win
                axes[r, c].imshow(draw_dets(imgs[i], b, s, cl)[y1:y2, x1:x2])
                axes[r, c].set_title(zoom_title(f'{lab}{" + SAHI" if sahi else ""}: ', b, win), fontsize=10)
                axes[r, c].axis('off')
        fig.suptitle(f'{info[i]["file_name"]}: full image (left) vs SAHI tiles (right), ground truth has '
                     f'{zoom_title("x: ", gts[i][0], win).split(": ")[1]}', x=0.01, ha='left', fontsize=11)
        out.append(_save(fig, COMPARE / f'sahi_{k}.png'))
    # every image in one grid: zoomed crops, ground truth then each model
    cols = len(mm) + 1
    fig, axes = plt.subplots(len(ids), cols, figsize=(4.2 * cols, 2.9 * len(ids) + 0.6), squeeze=False)
    for r, i in enumerate(ids):
        win = dense_crop(gts[i][0], *imgs[i].shape[:2])
        x1, y1, x2, y2 = win
        for c, (title, im, boxes) in enumerate(panels(i)):
            axes[r, c].imshow(im[y1:y2, x1:x2])
            axes[r, c].set_title(zoom_title(title, boxes, win), fontsize=9)
            axes[r, c].axis('off')
    fig.suptitle(f'Zoomed busy areas of {len(ids)} test images (confidence: {confs}, box color = class)', x=0.01, ha='left')
    out.append(_save(fig, COMPARE / 'compare_grid.png'))
    log(f'comparison figures: {len(out)} in {rel(COMPARE)}')
    return out


# Video helpers and demo samples

def even_resize(img, max_w):
    '''Shrink to max_w wide with even sides (needed by the H.264 video encoder).'''
    import cv2
    h, w = img.shape[:2]
    s = min(1.0, max_w / w)
    nw, nh = max(int(w * s) // 2 * 2, 2), max(int(h * s) // 2 * 2, 2)
    return img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def video_writer(path, fps):
    import imageio.v2 as iio
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # yuv420p plays in every browser, faststart lets playback start before the file is fully loaded
    return iio.get_writer(str(path), fps=max(fps, 1), codec='libx264', macro_block_size=1, quality=6,
                          pixelformat='yuv420p', output_params=['-movflags', '+faststart'], ffmpeg_log_level='error')


def iter_frames(video, stride, limit):
    '''(frame index, RGB frame) of a video, every stride-th frame, at most limit frames.'''
    import cv2
    cap = cv2.VideoCapture(video)
    idx, done = 0, 0
    try:
        while done < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                done += 1
            idx += 1
    finally:
        cap.release()


def sample_clip():
    '''Short clip from the VisDrone test-dev sequence with the most frames (frames are far apart, so motion is jumpy).'''
    dc = CFG['demo']
    out = DOWNLOADS / 'samples' / 'visdrone_testdev_clip.mp4'
    if out.exists():
        return out
    split = CFG['evaluation']['report_split']
    seqs = defaultdict(list)
    for im in load_coco(split)['images']:
        seqs[(im['file_name'].split('_')[0], im['width'], im['height'])].append(im['file_name'])
    frames = sorted(max(seqs.values(), key=len))[:dc['clip_frames']]
    tmp = out.with_name('clip_tmp.mp4')
    with video_writer(tmp, dc['clip_fps']) as w:
        for f in frames:
            w.append_data(even_resize(read_rgb(split_dir(split) / 'images' / f), dc['video_max_width']))
    os.replace(tmp, out)
    print(f'Sample clip: {len(frames)} frames saved to {rel(out)}')
    return out


def sample_videos():
    '''Demo videos: the VisDrone sample clip, any URL in config, and every .mp4 put in downloads/samples.'''
    folder = DOWNLOADS / 'samples'
    folder.mkdir(parents=True, exist_ok=True)
    for url in CFG['demo'].get('sample_video_urls') or []:
        try:
            download(url, folder / Path(url.split('?')[0]).name)
        except Exception as e:
            print(f'Sample video not downloaded ({type(e).__name__}): {url}')
    kept = sorted(SAMPLES.glob('*.mp4'))
    if not kept:
        try:
            sample_clip()
        except Exception as e:
            print(f'Sample clip not made ({type(e).__name__}: {e})')
    # the clip in samples/ is a smaller copy, so a same-named one in downloads/samples is skipped
    extra = [p for p in folder.glob('*.mp4') if p.name != 'clip_tmp.mp4' and p.name not in {k.name for k in kept}]
    return kept + sorted(extra)


def export_samples(split=None):
    '''Copy the comparison test images and a small sample clip into samples/ so the demo works without the dataset.'''
    split = split or CFG['evaluation']['report_split']
    SAMPLES.mkdir(parents=True, exist_ok=True)
    files = {im['id']: im['file_name'] for im in load_coco(split)['images']}
    for i in compare_ids(split):
        shutil.copy2(split_dir(split) / 'images' / files[i], SAMPLES / files[i])
    dc, clip = CFG['demo'], sample_clip()
    import imageio.v2 as iio
    with video_writer(SAMPLES / clip.name, dc['clip_fps']) as w:
        for frame in iio.get_reader(str(clip)):
            w.append_data(even_resize(frame, dc['samples_clip_width']))
    log(f'samples: {len(list(SAMPLES.glob("*.jpg")))} images and {clip.name} in {rel(SAMPLES)}')


def export_video_samples(zip_path=None):
    '''Demo clips in samples/: the busiest VisDrone2019-VID sequences from different scenes (zip read in place).'''
    dc = CFG['demo']
    zpath = Path(zip_path) if zip_path else DOWNLOADS / 'vid' / 'VisDrone2019-VID-val.zip'
    if not zpath.exists():
        print(f'{zpath.name} not found. Recommended: download VisDrone2019-VID-val.zip (see README) into downloads/vid/')
        return []
    import cv2
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        frames = defaultdict(list)
        for n in names:
            if '/sequences/' in n and n.endswith('.jpg'):
                frames[n.split('/sequences/')[1].split('/')[0]].append(n)
        # objects per frame from the annotation files, to pick busy clips
        busy = {}
        for seq, fs in frames.items():
            ann = [n for n in names if n.endswith(f'annotations/{seq}.txt')]
            lines = z.read(ann[0]).decode().splitlines() if ann else []
            busy[seq] = len(lines) / max(len(fs), 1)
        stride = max(1, round(dc['clip_source_fps'] / dc['samples_clip_fps']))
        need = dc['clip_seconds'] * dc['samples_clip_fps'] * stride
        picked, scenes = [], set()
        for seq in sorted(busy, key=busy.get, reverse=True):
            scene = seq.split('_')[0]
            if len(frames[seq]) >= need and scene not in scenes:
                picked.append(seq)
                scenes.add(scene)
            if len(picked) == dc['video_clips']:
                break
        out = []
        for seq in picked:
            dst = SAMPLES / f'visdrone_vid_{seq}.mp4'
            with video_writer(dst, dc['samples_clip_fps']) as w:
                for n in sorted(frames[seq])[:need:stride]:
                    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
                    w.append_data(even_resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), dc['samples_clip_width']))
            out.append(dst)
            print(f'{dst.name}: {busy[seq]:.0f} objects per frame, {dst.stat().st_size / 1e6:.1f} MB')
    log(f'video samples: {len(out)} clips in {rel(SAMPLES)}')
    return out


# Shared demo models (zip on a release)

def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def clean_yolo_checkpoint(src, dst):
    '''Copy of a YOLO checkpoint for sharing: EMA weights only, no optimizer, no machine paths or time zone.'''
    import torch
    ck = torch.load(src, map_location='cpu', weights_only=False)
    ck['model'] = (ck['ema'] if ck.get('ema') is not None else ck['model']).half()
    for k in ('ema', 'optimizer', 'scaler', 'updates', 'git', 'train_results'):
        ck.pop(k, None)

    def scrub(v):
        # absolute paths become file names, so the checkpoint does not show where it was trained
        if isinstance(v, str) and (v.startswith('/') or ':\\' in v or ':/' in v):
            return Path(v).name
        if isinstance(v, dict):
            return {k: scrub(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(scrub(x) for x in v)
        return v

    ck['train_args'] = scrub(ck.get('train_args', {}))
    # the model object keeps its own copy of the train args and the path of the starting weights
    m = ck['model']
    if isinstance(getattr(m, 'args', None), dict):
        m.args = scrub(m.args)
    for attr in ('pt_path', 'yaml_file'):
        if isinstance(getattr(m, attr, None), str):
            setattr(m, attr, scrub(getattr(m, attr)))
    ck['date'] = str(ck.get('date', ''))[:10]
    torch.save(ck, dst)
    return dst


def pack_models():
    '''Zip the demo models (config demo.pack_models) for sharing. D-FINE is saved without optimizer state (about 3x smaller).'''
    names = [resolve_name(n) for n in CFG['demo']['pack_models']]
    out = DOWNLOADS / 'skyscout_models.zip'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = DOWNLOADS / 'pack_tmp'
    tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
        for n in names:
            src, small = model_path(n), tmp / model_path(n).name
            if experiment(n)['family'] == 'dfine':
                load_runner(n).det.save_weights(str(small))
                _RUNNERS.pop(n, None)
            else:
                clean_yolo_checkpoint(src, small)
            z.write(small, f'models/{src.name}')
            z.write(MODELS / f'{n}.json', f'models/{n}.json')
    shutil.rmtree(tmp, ignore_errors=True)
    log(f'packed {len(names)} models into {rel(out)} ({out.stat().st_size / 1e6:.0f} MB), sha256 {sha256(out)}')
    return out


def fetch_models(url=None):
    '''Unzip the demo models into models/ if missing. url: link or path, else SKYSCOUT_MODELS_URL, else demo.models_url.'''
    names = [resolve_name(n) for n in CFG['demo']['pack_models']]
    if all(n and model_path(n).exists() for n in names):
        return MODELS
    url = url or os.environ.get('SKYSCOUT_MODELS_URL') or CFG['demo'].get('models_url')
    if not url:
        print('No trained models found. Recommended: copy them into models/ or set demo.models_url in config.yaml')
        return None
    zpath = Path(url) if Path(url).exists() else download(url, DOWNLOADS / 'skyscout_models.zip')
    # .pt files are pickles, so only unpack the exact zip that was published
    want = CFG['demo'].get('models_sha256')
    if want and sha256(zpath) != want:
        if zpath.parent == DOWNLOADS:
            zpath.unlink()
        raise ValueError(f'{zpath.name} does not match demo.models_sha256, not unpacked. Recommended: download it again')
    with zipfile.ZipFile(zpath) as z:
        z.extractall(ROOT)
    print(f'Models ready: {", ".join(n for n in names if model_path(n).exists())}')
    return MODELS


# Gradio demo

def detect(runner, img, conf, tiles=False):
    '''One image -> ((boxes, scores, classes), times in ms).'''
    if tiles:
        return sahi_predict(runner, img, conf)
    out, t = runner.predict([img], conf)
    return out[0], t


def demo_label(name):
    '''Friendly model name in the demo: report label of a main model, or of the run it stands in for.'''
    for key, label in CFG['report']['main_models'].items():
        key = resolve_name(key)
        if key and (name == key or (name in warm_chain(key) and not model_path(key).exists())):
            return label
    return name


def demo_mains(choices):
    '''Main models available here, each falling back along its warm-start chain (the shared zip has only the final D-FINE run).'''
    out = []
    for key in CFG['report']['main_models']:
        key = resolve_name(key)
        found = [n for n in ([key] + warm_chain(key)[::-1] if key else []) if n in choices]
        out += found[:1]
    return out


def short_label(name, sahi=False):
    return demo_label(name).split(' (')[0] + (' + SAHI' if sahi else '')


def model_badge(name):
    '''Monogram, badge color and architecture of a model in the demo.'''
    if experiment(name)['family'] == 'yolo':
        ver = ''.join(ch for ch in name.split('_')[0] if ch.isdigit())
        return f'Y{ver}', '#2563eb' if ver == '11' else '#0891b2', 'CNN \\00b7  one-stage'
    return 'DF', '#7c3aed', 'CNN backbone + Transformer'


def model_facts(name):
    '''Saved test-set scores, one-GPU latency and train time of a model (read from results/, works without the dataset).'''
    split = CFG['evaluation']['report_split']
    m = metrics_for(name, split)
    if not m:
        return None
    entry = read_json(RESULTS / 'latency.json', {}).get(name)
    lat = entry['latency_ms']['total'] if entry else m['latency_ms']['total']
    tot = chain_totals(name, split) if warm_chain(name) else None
    train_s = tot['train_seconds'] if tot else m.get('train_seconds') or 0
    return {'mAP@50-95': 100 * m['map50_95'], 'mAP@50': 100 * m['map50'], 'AP small': 100 * m['ap_small'],
            'Precision': 100 * m['precision'], 'Recall': 100 * m['recall'], 'F1': 100 * m['f1'],
            'params': m['params'] / 1e6, 'gflops': m.get('gflops'), 'ms': lat, 'train_h': train_s / 3600,
            'family': m['family'], 'setup': m['setup'], 'imgsz': m['imgsz'], 'conf': best_conf(name, split), 'split': split}


def models_table_html(names, selected):
    '''All models side by side so the differences help pick (best value per column in green, selected rows highlighted).'''
    facts = {n: model_facts(n) for n in names}
    facts = {n: f for n, f in facts.items() if f}
    if not facts:
        return ''
    cols = [('mAP@50-95', 'mAP', True, '{:.1f}'), ('AP small', 'AP small', True, '{:.1f}'),
            ('F1', 'F1', True, '{:.1f}'), ('ms', 'ms', False, '{:.0f}')]
    best = {c: (max if hi else min)(f[c] for f in facts.values()) for c, _, hi, _ in cols}
    head = '<tr><th>Model</th>' + ''.join(f'<th>{t}</th>' for _, t, _, _ in cols) + '</tr>'
    rows = ''
    for n, f in facts.items():
        cells = ''.join(f'<td class="{"best" if f[c] == best[c] else ""}">{fmt.format(f[c])}</td>' for c, _, _, fmt in cols)
        rows += f'<tr class="{"sel" if n in (selected or []) else ""}"><td>{demo_label(n)}</td>{cells}</tr>'
    return (f'<div class="sk-card"><div class="sk-card-title">All models</div><table class="sk-cmp">{head}{rows}</table>'
            '<table class="sk-abbr"><tr><td>mAP</td><td>mAP@50-95, the main accuracy score</td></tr>'
            '<tr><td>AP small</td><td>accuracy on objects under 32 x 32 px</td></tr>'
            '<tr><td>ms</td><td>time per image</td></tr>'
            '<tr><td class="best">Green</td><td>best in the column</td></tr>'
            '<tr><td><span class="sk-selchip">Highlighted</span></td><td>selected models</td></tr></table></div>')


def selected_table_html(names):
    '''Every saved score of the selected models, one column per model (best per row in green).'''
    facts = {n: model_facts(n) for n in names or []}
    facts = {n: f for n, f in facts.items() if f}
    if not facts:
        return '<div class="sk-card">Select at least one model.</div>'
    rows = [('mAP@50-95', '{:.1f}%', True), ('mAP@50', '{:.1f}%', True), ('AP small', '{:.1f}%', True),
            ('Precision', '{:.1f}%', True), ('Recall', '{:.1f}%', True), ('F1', '{:.1f}%', True),
            ('params', '{:.1f} M', False), ('gflops', '{:.1f}', False), ('ms', '{:.0f} ms', False),
            ('train_h', '{:.1f} h', False), ('conf', '{:.2f}', None)]
    names_ = {'params': 'Parameters', 'gflops': 'GFLOPs', 'ms': 'Latency', 'train_h': 'Train time', 'conf': 'Best-F1 conf'}
    head = '<tr><th></th>' + ''.join(f'<th>{short_label(n)}</th>' for n in facts) + '</tr>'
    kind = '<tr><td>Type</td>' + ''.join(f'<td>{"CNN" if f["family"] == "yolo" else "Transformer"}</td>' for f in facts.values()) + '</tr>'
    body = kind
    for key, fmt, hi in rows:
        vals = [f[key] for f in facts.values()]
        ok = [v for v in vals if v is not None]
        best = (max(ok) if hi else min(ok)) if ok and hi is not None and len(facts) > 1 else None
        cells = ''.join(f'<td class="{"best" if v is not None and v == best else ""}">{fmt.format(v) if v is not None else "n/a"}</td>' for v in vals)
        body += f'<tr><td>{names_.get(key, key)}</td>{cells}</tr>'
    split = next(iter(facts.values()))['split']
    return (f'<div class="sk-card"><div class="sk-card-title">Selected models</div><table class="sk-cmp sk-sel">{head}{body}</table>'
            f'<div class="sk-note">Saved scores on the VisDrone {split} split, latency at batch 1.</div></div>')


def unique_boxes(runs, iou=0.5):
    '''Per run: which boxes no other run found (no box of another run overlaps by IoU >= iou, any class).'''
    out = {}
    for k, r in runs.items():
        others = [o['b'] for j, o in runs.items() if j != k and len(o['b'])]
        if not len(r['b']) or not others:
            out[k] = np.zeros(len(r['b']), bool)
            continue
        out[k] = box_iou(r['b'], np.concatenate(others)).max(1) < iou
    return out


def run_variants(mode):
    '''SAHI setting -> list of variants per model (False = full image, True = SAHI tiles).'''
    return {'On': [True], 'Compare': [False, True]}.get(mode, [False])


def keep_classes(d, classes):
    b, s, c = d
    m = np.isin(c, [NAMES.index(x) for x in classes or []])
    return b[m], s[m], c[m]


def run_marks(runs, highlight):
    '''Boxes only one model found in its row (when highlight is on), and boxes SAHI adds over the full image.'''
    uniq = {}
    if highlight:
        for v in {k[1] for k in runs}:
            group = {k: {'b': d[0]} for k, d in runs.items() if k[1] == v}
            if len(group) > 1:
                uniq.update(unique_boxes(group))
    added = {}
    for (m, sahi), (b, _, _) in runs.items():
        if sahi and (m, False) in runs:
            fb = runs[(m, False)][0]
            added[(m, sahi)] = box_iou(b, fb).max(1) < 0.5 if len(b) and len(fb) else np.ones(len(b), bool)
    return uniq, added


def draw_tile(img, d, unique=None, added=None, show_sahi=False, width=640):
    '''One model's detections, resized to width. unique = magenta (only this run), added = lime (SAHI found it, full image did not).'''
    import cv2
    s = width / img.shape[1]
    tile = cv2.resize(img, (width, max(1, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    b, _, c = d
    boxes = (b * s).astype(int)
    t = max(1, round(width / 700))
    u = unique if unique is not None else np.zeros(len(b), bool)
    a = added if (show_sahi and added is not None) else np.zeros(len(b), bool)
    fill = tile.copy()
    for (x1, y1, x2, y2), k, ui, ai in zip(boxes, c, u, a):
        if ui or ai:
            cv2.rectangle(fill, (x1, y1), (x2, y2), (255, 0, 255) if ui else (0, 255, 120), -1)
        # with highlights on, shared boxes go grey so the highlighted ones stand out
        dim = (unique is not None or a.any()) and not (ui or ai)
        col = (170, 170, 170) if dim else tuple(int(BOX_COLORS[k][j:j + 2], 16) for j in (1, 3, 5))
        cv2.rectangle(tile, (x1, y1), (x2, y2), col, 1 if dim else t)
    if u.any() or a.any():
        tile = cv2.addWeighted(fill, 0.3, tile, 0.7, 0)
        for (x1, y1, x2, y2), ui, ai in zip(boxes, u, a):
            if ui or ai:
                cv2.rectangle(tile, (x1, y1), (x2, y2), (255, 0, 255) if ui else (0, 255, 120), t + 1)
    return tile


def caption_bar(width, title, line):
    '''Dark label strip above a tile: model name and its numbers.'''
    import cv2
    # big enough to read when the whole grid is shrunk to fit the page
    f = max(0.6, width / 850)
    h = int(48 * f / 0.5)
    bar = np.full((h, width, 3), (30, 41, 59), np.uint8)
    th = max(2, round(f * 2))
    cv2.putText(bar, title, (int(12 * f), int(h * 0.44)), cv2.FONT_HERSHEY_SIMPLEX, f * 1.1, (255, 255, 255), th, cv2.LINE_AA)
    cv2.putText(bar, line, (int(12 * f), int(h * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, f * 0.9, (203, 213, 225), max(1, th - 1), cv2.LINE_AA)
    return bar


def tile_line(d, u=None, a=None):
    return f'{len(d[0])} objects' + (f'  |  {int(u.sum())} only here' if u is not None else '') + \
        (f'  |  SAHI adds {int(a.sum())}' if a is not None else '')


def compose_grid(img, runs_f, models, variants, highlight, show_sahi, width):
    '''Side-by-side picture: one column per model, one row per SAHI variant, a label strip above each tile.'''
    uniq, added = run_marks(runs_f, highlight)
    gap, bg = 8, (15, 23, 42)
    rows = []
    for v in variants:
        tiles = []
        for m in models:
            k = (m, v)
            d, u, a = runs_f[k], uniq.get(k), added.get(k)
            t = draw_tile(img, d, u, a, show_sahi, width)
            tiles.append(np.vstack([caption_bar(t.shape[1], short_label(m, v), tile_line(d, u, a)), t]))
        sep = np.full((tiles[0].shape[0], gap, 3), bg, np.uint8)
        rows.append(np.hstack([x for t in tiles for x in (t, sep)][:-1]))
    sep = np.full((gap, rows[0].shape[1], 3), bg, np.uint8)
    return np.vstack([x for r in rows for x in (r, sep)][:-1]), uniq, added


def results_html(cols, rows, note=''):
    '''One column per run, one row per measure: (name, shown values, numbers, 'max'/'min'/None). Best run in green.'''
    head = '<tr><th></th>' + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>'
    body = ''
    for name, shown, nums, better in rows:
        ok = [x for x in nums if x is not None] if nums else []
        best = (max(ok) if better == 'max' else min(ok)) if better and len(ok) > 1 and len(set(ok)) > 1 else None
        cells = ''.join(f'<td class="{"win" if best is not None and x == best else ""}">{v}</td>'
                        for v, x in zip(shown, nums or [None] * len(shown)))
        body += f'<tr><td>{name}</td>{cells}</tr>'
    tail = f'<div class="sk-note">{note}</div>' if note else ''
    return f'<div class="sk-res"><table>{head}{body}</table>{tail}</div>'


DEMO_CSS = '''
.sk-header {padding: 20px 24px; border-radius: 18px; color: #fff;
            background: linear-gradient(120deg, #312e81 0%, #4338ca 45%, #0e7490 100%)}
.sk-header h1 {margin: 0; font-size: 1.7rem; font-weight: 700; color: #fff; letter-spacing: -0.01em}
.sk-header p {margin: 6px 0 0; opacity: .88; font-size: .95rem; color: #fff}
.sk-chips {margin-top: 10px}
.sk-chips span {display: inline-block; padding: 3px 11px; margin: 0 6px 6px 0; border-radius: 999px;
                background: rgba(255,255,255,.16); font-size: .78rem; color: #fff}
.sk-panel {border: 1px solid var(--border-color-primary); border-radius: 18px; padding: 10px 12px !important;
           background: var(--background-fill-secondary); gap: 10px !important}
.sk-step {display: flex; align-items: center; gap: 8px; font-weight: 650; font-size: .92rem; margin: 6px 2px -2px}
.sk-step b {display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; border-radius: 50%;
            background: var(--color-accent); color: #fff; font-size: .75rem}
.sk-box {border: 1px solid var(--border-color-primary) !important; border-radius: 14px !important;
         background: var(--block-background-fill) !important; padding: 8px 10px !important}
.sk-card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 12px 14px;
          background: var(--block-background-fill)}
.sk-card-title {font-weight: 650; font-size: .95rem; margin-bottom: 8px}
table.sk-cmp {width: 100%; border-collapse: collapse; font-size: .84rem; margin: 0}
table.sk-cmp th {padding: 4px; border: 0; text-align: right; font-weight: 600; font-size: .74rem;
                 color: var(--body-text-color-subdued); background: none}
table.sk-cmp td {padding: 5px 4px; border: 0; border-top: 1px solid var(--border-color-primary); text-align: right;
                 font-variant-numeric: tabular-nums}
table.sk-cmp th:first-child, table.sk-cmp td:first-child {text-align: left}
table.sk-sel td:first-child {color: var(--body-text-color-subdued)}
table.sk-cmp tr.sel td {background: var(--color-accent-soft); font-weight: 650}
table.sk-cmp td.best {color: #16a34a; font-weight: 700}
.sk-note {font-size: .74rem; color: var(--body-text-color-subdued); margin-top: 8px}
.sk-scale {display: flex; justify-content: space-between; gap: 10px; font-size: .74rem; line-height: 1.25;
           color: var(--body-text-color-subdued); margin: 2px 2px -6px}
.sk-scale span:last-child {text-align: right}
.sk-scale b {color: var(--body-text-color); font-weight: 600}
.sk-hint {font-weight: 400; font-size: .76rem; color: var(--body-text-color-subdued); margin-left: 6px}
.sk-legend-note {font-size: .74rem; color: var(--body-text-color-subdued); margin-top: 4px}
.sk-card tr {border: 0 !important}
.sk-card table, .sk-card th, .sk-card td {border-left: 0 !important; border-right: 0 !important}
.sk-card table {border-top: 0 !important; border-bottom: 0 !important}
.sk-card tr:first-child th {border-top: 0 !important}
#sk-models .wrap, #sk-sahi .wrap {display: flex !important; flex-direction: column; gap: 6px}
#sk-models label, #sk-sahi label {width: 100%; margin: 0 !important}
#sk-classes .wrap {gap: 6px}
#sk-classes label {padding: 4px 9px !important}
#sk-stats table {font-size: .9rem}
table.sk-abbr {width: 100%; margin-top: 8px; border-collapse: collapse; font-size: .74rem; color: var(--body-text-color-subdued)}
table.sk-abbr td {padding: 1px 4px 1px 0; border: 0 !important; vertical-align: top}
table.sk-abbr td:first-child {white-space: nowrap; font-weight: 600; color: var(--body-text-color); width: 1%; padding-right: 10px}
table.sk-abbr td.best {color: #16a34a}
.sk-selchip {background: var(--color-accent-soft); padding: 0 4px; border-radius: 4px}
.sk-desc {font-size: .78rem; line-height: 1.4; color: var(--body-text-color-subdued); margin: 6px 4px 2px 32px}
.sk-key {display: flex; flex-wrap: wrap; gap: 14px; font-size: .82rem; margin: 2px 0}
.sk-key span {display: inline-flex; align-items: center; gap: 6px}
.sk-key i {display: inline-block; width: 14px; height: 14px; border-radius: 3px}
.sk-sum {font-size: .88rem; line-height: 1.5}
.sk-pick {font-weight: 650; font-size: .92rem; margin: 2px 0 4px}
.sk-pick span {font-weight: 400; font-size: .78rem; color: var(--body-text-color-subdued)}
.sk-actions button {min-height: 44px}
.sk-subtitle {font-weight: 650; font-size: .85rem; padding: 8px 12px 0; letter-spacing: .02em; text-transform: uppercase;
              color: var(--body-text-color-subdued)}
/* result tables: soft rows, one column per model, the best model of each row in a green pill */
.sk-res {border: 1px solid var(--border-color-primary); border-radius: 14px; overflow-x: auto; background: var(--block-background-fill)}
.sk-res table {width: 100%; border-collapse: collapse; font-size: .88rem; margin: 0; border: 0 !important}
.sk-res tr {border: 0 !important}
.sk-res th {padding: 10px 12px; text-align: right; font-weight: 650; font-size: .8rem; border: 0 !important;
            background: var(--background-fill-secondary); white-space: nowrap}
.sk-res td {padding: 8px 12px; text-align: right; border: 0 !important; border-top: 1px solid var(--border-color-primary) !important;
            font-variant-numeric: tabular-nums}
.sk-res th:first-child, .sk-res td:first-child {text-align: left; color: var(--body-text-color-subdued); font-weight: 500}
.sk-res tr:hover td {background: var(--background-fill-secondary)}
.sk-res td.win {color: #16a34a; font-weight: 700}
.sk-res td.win::after {content: ''; display: inline-block; width: 7px; height: 7px; margin-left: 6px; border-radius: 50%;
                       background: #16a34a; vertical-align: 1px}
.sk-res .sk-note {padding: 6px 12px 9px; margin: 0; border-top: 1px solid var(--border-color-primary)}
.sk-res-title {font-weight: 650; font-size: .9rem; margin: 6px 2px 6px}
.sk-dot {display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 7px; vertical-align: 0}
/* confidence: one clean card, slim sliders without the repeated min/max numbers */
#sk-conf {border: 1px solid var(--border-color-primary); border-radius: 14px; background: var(--block-background-fill);
          padding: 8px 14px 12px !important; gap: 2px !important}
#sk-conf > .block, #sk-conf .block {border: 0 !important; box-shadow: none !important; background: transparent !important;
          padding: 6px 0 !important; margin: 0 !important}
#sk-conf .form {border: 0 !important; box-shadow: none !important; background: transparent !important; gap: 4px !important}
#sk-conf .min_value, #sk-conf .max_value {display: none}
#sk-conf .head {margin-bottom: 2px}
#sk-conf .head span[data-testid=block-info] {font-size: .86rem; font-weight: 550}
#sk-conf input[type=number] {width: 58px; text-align: center; font-weight: 650; font-variant-numeric: tabular-nums;
          border-radius: 8px; padding: 2px 4px}
#sk-conf .reset-button {opacity: .55}
#sk-conf .reset-button:hover {opacity: 1}
#sk-conf input[type=range] {accent-color: var(--color-accent)}
.sk-scale2 {margin-top: 6px}
.sk-scale2 .bar {height: 4px; border-radius: 4px; background: linear-gradient(90deg, #f59e0b 0%, #a3a3a3 50%, #6366f1 100%); opacity: .7}
.sk-scale2 .ends {display: flex; justify-content: space-between; font-size: .72rem; color: var(--body-text-color-subdued); margin-top: 4px}
/* models: a badge in front of each name and the architecture under it (set per model in launch_demo) */
#sk-models label span {line-height: 1.25}
#sk-models label span::before {display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 22px;
          border-radius: 6px; color: #fff; font-size: .68rem; font-weight: 750; letter-spacing: .02em; margin-right: 10px;
          vertical-align: middle}
#sk-models label span::after {display: block; font-size: .72rem; font-weight: 400; color: var(--body-text-color-subdued);
          margin: 1px 0 0 44px}
'''

# one colored square per class in the class filter, same colors as the boxes
DEMO_CSS += ''.join(f'#sk-classes label:nth-child({k + 1}) span::before {{content: ""; display: inline-block; width: 10px; '
                    f'height: 10px; border-radius: 3px; margin-right: 6px; background: {c}}}\n' for k, c in enumerate(BOX_COLORS))

# plays, pauses and seeks every video marked sk-sync together (original and side-by-side result)
SYNC_JS = '''<script>
(() => {
  let busy = false;
  const peers = v => v.closest('.sk-sync') ? [...document.querySelectorAll('.sk-sync video')].filter(x => x !== v) : [];
  const mirror = fn => e => {
    const v = e.target;
    if (busy || !(v instanceof HTMLVideoElement)) return;
    const others = peers(v);
    if (!others.length) return;
    busy = true;
    others.forEach(o => { try { fn(v, o); } catch (err) {} });
    setTimeout(() => { busy = false; }, 80);
  };
  document.addEventListener('play', mirror((v, o) => { o.currentTime = v.currentTime; o.play().catch(() => {}); }), true);
  document.addEventListener('pause', mirror((v, o) => o.pause()), true);
  document.addEventListener('seeked', mirror((v, o) => { if (Math.abs(o.currentTime - v.currentTime) > 0.15) o.currentTime = v.currentTime; }), true);
  document.addEventListener('ratechange', mirror((v, o) => { o.playbackRate = v.playbackRate; }), true);
})();
</script>'''

_DEMO = []

def launch_demo(name=None, share=None):
    '''Gradio app: run one or more models on a drone photo or video and compare them side by side.'''
    import hashlib
    import gradio as gr
    import pandas as pd
    dc = CFG['demo']
    choices = [n for n in CFG['experiments'] if model_path(n).exists()]
    if not choices:
        raise FileNotFoundError('No fine-tuned models yet. Recommended: train at least one experiment first')
    split = CFG['evaluation']['report_split']
    mains = demo_mains(choices)
    default = [name] if name else (mains or choices[:1])
    stride, limit = max(1, dc['video_stride']), dc['video_max_frames']
    RUN, RERUN = '▶ Run selected models', '↻ Re-run fresh'
    sahi_modes = [('Off: whole image only', 'Off'), ('On: tiles only', 'On'), ('Compare: with and without tiles', 'Compare')]
    warm = set()

    def conf_map(models, same, shared, vals):
        '''Confidence per selected model: one shared value, or each model's own slider.'''
        return {m: round(float(shared if same else vals[choices.index(m)]), 2) for m in models or []}

    def cache_keys(models, mode, confs):
        return [(m, v, confs[m]) for v in run_variants(mode) for m in models or []]

    def timed_detect(m, v, img, c):
        # the first call of a model also loads and compiles it, so it is run once untimed
        runner = load_runner(m)
        if (m, v) not in warm:
            detect(runner, img, c, v)
            warm.add((m, v))
        t0 = time.perf_counter()
        d, _ = detect(runner, img, c, v)
        return d, (time.perf_counter() - t0) * 1e3

    def color_key(uniq, added, show_sahi):
        items = []
        if uniq:
            items += [('#ff00ff', 'only this model found it'), ('#aaaaaa', 'other models found it too')]
        if added and show_sahi:
            items.append(('#00ff78', 'found only with SAHI tiles'))
        return '<div class="sk-key">' + ''.join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + '</div>' if items else ''

    def sahi_summary(models, runs_f, added):
        lines = [f'<b>{short_label(m)}</b>: {len(runs_f[(m, False)][0])} objects &rarr; {len(runs_f[(m, True)][0])} with SAHI '
                 f'(<b>+{int(added[(m, True)].sum())} new</b>)' for m in models if (m, True) in added]
        return '<div class="sk-sum">' + '<br>'.join(lines) + '</div>' if lines else ''

    def class_html(cols, per_run, kind, title):
        '''Objects per class, one column per run, the run that found the most of a class highlighted.'''
        rows = []
        for k, n in enumerate(NAMES):
            nums = [float(per_run[c][k]) for c in cols]
            if any(nums):
                shown = [f'{x:.1f}' if kind == 'avg' else str(int(x)) for x in nums]
                rows.append((f'<i class="sk-dot" style="background:{BOX_COLORS[k]}"></i>{n}', shown, nums, 'max'))
        if not rows:
            return ''
        return f'<div class="sk-res-title">{title}</div>' + results_html(cols, rows)

    def need_run():
        return (f'<div class="sk-sum">New settings: click <b>{RUN}</b> to run them. '
                'Settings you already ran show up right away.</div>')

    # Photo

    def photo_view(image, state, models, mode, classes, highlight, show_sahi, same, shared, *vals):
        if image is None or not models:
            return None, '', '', f'<div class="sk-sum">Pick a photo and at least one model, then click <b>{RUN}</b>.</div>'
        confs = conf_map(models, same, shared, vals)
        keys = cache_keys(models, mode, confs)
        runs = (state or {}).get('runs', {})
        if any(k not in runs for k in keys):
            return None, '', '', need_run()
        variants = run_variants(mode)
        runs_f = {(m, v): keep_classes(runs[(m, v, c)]['d'], classes) for m, v, c in keys}
        width = {1: 1400, 2: 1000, 3: 820}.get(len(models), 640)
        grid, uniq, added = compose_grid(image, runs_f, models, variants, highlight, show_sahi, width)
        order = [(m, v) for m, v, _ in keys]
        cols = [short_label(*k) for k in order]
        objs = [len(runs_f[k][0]) for k in order]
        rows = [('Objects', [str(x) for x in objs], objs, 'max')]
        if uniq:
            u = [int(uniq[k].sum()) if k in uniq else None for k in order]
            rows.append(('Only this model', [str(x) if x is not None else '-' for x in u], u, 'max'))
        if added:
            a = [int(added[k].sum()) if k in added else None for k in order]
            rows.append(('SAHI adds', [f'+{x}' if x is not None else '-' for x in a], a, 'max'))
        ms = [runs[k]['ms'] for k in keys]
        rows += [('Confidence', [f'{c:.2f}' for _, _, c in keys], None, None),
                 ('Time', [f'{x:.0f} ms' for x in ms], ms, 'min')]
        per_run = {short_label(m, v): np.bincount(runs_f[(m, v)][2], minlength=NC) for m, v in order}
        info = color_key(uniq, added, show_sahi) + sahi_summary(models, runs_f, added)
        note = 'Green = highest in the row (fastest for time). More boxes is not always better, some are false alarms.'
        return grid, results_html(cols, rows, note), class_html(cols, per_run, 'count', 'Objects per class'), info

    def on_photo(force, image, models, mode, classes, highlight, show_sahi, state, same, shared, *vals, progress=gr.Progress()):
        if image is not None and models:
            key = hashlib.md5(np.ascontiguousarray(image[::7, ::7]).tobytes()).hexdigest()
            if not state or state.get('key') != key:
                state = {'key': key, 'runs': {}}
            keys = cache_keys(models, mode, conf_map(models, same, shared, vals))
            todo = [k for k in keys if force or k not in state['runs']]
            for i, (m, v, c) in enumerate(todo):
                progress((i, len(todo)), desc=f'Running {short_label(m, v)}')
                d, ms = timed_detect(m, v, image, c)
                state['runs'][(m, v, c)] = {'d': d, 'ms': ms}
        return (state,) + photo_view(image, state, models, mode, classes, highlight, show_sahi, same, shared, *vals)

    # Video

    def video_view(video, vstate, models, mode, classes, highlight, show_sahi, same, shared, *vals, progress=gr.Progress()):
        if not video or not models:
            return None, '', '', None, f'<div class="sk-sum">Pick a video and at least one model, then click <b>{RUN}</b>. At most {limit} frames are used.</div>'
        confs = conf_map(models, same, shared, vals)
        keys = cache_keys(models, mode, confs)
        runs = (vstate or {}).get('runs', {})
        if any(k not in runs for k in keys):
            return None, '', '', None, need_run()
        # a finished side-by-side video is reused when the same settings come back
        rkey = (tuple(keys), tuple(classes or []), bool(highlight), bool(show_sahi))
        if rkey in vstate.get('renders', {}) and Path(vstate['renders'][rkey][0]).exists():
            return vstate['renders'][rkey]
        variants = run_variants(mode)
        width = {1: 960, 2: 800, 3: 640}.get(len(models), 480)
        fps = vstate['fps']
        order = [(m, v) for m, v, _ in keys]
        cols = [short_label(*k) for k in order]
        n = min(len(runs[k]['dets']) for k in keys)
        counts, only, adds = ({c: [] for c in cols} for _ in range(3))
        per_class = {c: np.zeros(NC) for c in cols}
        plot = []
        out_dir = RESULTS / 'demo'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{Path(video).stem}_compare_{int(time.time() * 1000)}.mp4'
        with video_writer(out_path, fps) as w:
            for i, (idx, rgb) in enumerate(iter_frames(video, stride, limit)):
                if i >= n:
                    break
                runs_f = {(m, v): keep_classes(runs[(m, v, c)]['dets'][i], classes) for m, v, c in keys}
                grid, uniq, added = compose_grid(rgb, runs_f, models, variants, highlight, show_sahi, width)
                w.append_data(even_resize(grid, 1920))
                for k, c in zip(order, cols):
                    counts[c].append(len(runs_f[k][0]))
                    per_class[c] += np.bincount(runs_f[k][2], minlength=NC)
                    if k in uniq:
                        only[c].append(int(uniq[k].sum()))
                    if k in added:
                        adds[c].append(int(added[k].sum()))
                    plot.append({'time_s': round(idx / (fps * stride), 2), 'run': c, 'count': len(runs_f[k][0])})
                progress((i + 1, n), desc='Drawing the side-by-side video')
        # keep only the newest videos on disk
        for old in sorted(out_dir.glob('*_compare_*.mp4'), key=os.path.getmtime)[:-12]:
            with contextlib.suppress(OSError):
                old.unlink()
        ms = [float(np.mean(runs[k]['ms'])) for k in keys]
        avg = [float(np.mean(counts[c])) for c in cols]
        mx = [max(counts[c]) for c in cols]
        rows = [('Avg objects per frame', [f'{x:.1f}' for x in avg], avg, 'max'),
                ('Max in one frame', [str(x) for x in mx], mx, 'max')]
        if any(only.values()):
            u = [float(np.mean(only[c])) if only[c] else None for c in cols]
            rows.append(('Only this model (avg)', [f'{x:.1f}' if x is not None else '-' for x in u], u, 'max'))
        if any(adds.values()):
            a = [float(np.mean(adds[c])) if adds[c] else None for c in cols]
            rows.append(('SAHI adds (avg)', [f'+{x:.1f}' if x is not None else '-' for x in a], a, 'max'))
        fps_ = [1000 / x for x in ms]
        rows += [('Confidence', [f'{c:.2f}' for _, _, c in keys], None, None),
                 ('Time per frame', [f'{x:.0f} ms' for x in ms], ms, 'min'),
                 ('Speed', [f'{x:.1f} FPS' for x in fps_], fps_, 'max')]
        table = class_html(cols, {c: per_class[c] / max(n, 1) for c in cols}, 'avg', 'Objects per class (average per frame)')
        uniq_any = {k: 1 for k in order if only[short_label(*k)]}
        added_any = {k: 1 for k in order if adds[short_label(*k)]}
        info = color_key(uniq_any, added_any, show_sahi) + \
            f'<div class="sk-sum">{n} frames. Counts are per frame, the same object in two frames counts twice.</div>'
        note = 'Green = highest in the row (fastest for time). More boxes is not always better, some are false alarms.'
        out = (str(out_path), results_html(cols, rows, note), table, pd.DataFrame(plot), info)
        vstate.setdefault('renders', {})[rkey] = out
        return out

    def on_video(force, video, models, mode, classes, highlight, show_sahi, vstate, same, shared, *vals, progress=gr.Progress()):
        if video and models:
            key = f'{video}:{os.path.getmtime(video)}'
            if not vstate or vstate.get('key') != key:
                import cv2
                cap = cv2.VideoCapture(video)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                vstate = {'key': key, 'runs': {}, 'renders': {}, 'fps': (cap.get(cv2.CAP_PROP_FPS) or 25.0) / stride,
                          'frames': min(math.ceil(total / stride), limit) if total else limit}
                cap.release()
            keys = cache_keys(models, mode, conf_map(models, same, shared, vals))
            todo = [k for k in keys if force or k not in vstate['runs']]
            if todo:
                vstate['renders'] = {}
            for j, (m, v, c) in enumerate(todo):
                dets, ms = [], []
                for i, (_, rgb) in enumerate(iter_frames(video, stride, limit)):
                    d, t = timed_detect(m, v, rgb, c)
                    dets.append(d)
                    ms.append(t)
                    progress((i + 1, vstate['frames']), desc=f'{short_label(m, v)} ({j + 1}/{len(todo)}): detecting frames')
                vstate['runs'][(m, v, c)] = {'dets': dets, 'ms': ms}
        return (vstate,) + video_view(video, vstate, models, mode, classes, highlight, show_sahi, same, shared, *vals, progress=progress)

    # test images kept in samples/ (works without the dataset), else picked from the dataset
    img_examples = [[str(p)] for p in sorted(SAMPLES.glob('*.jpg'))]
    if not img_examples:
        with contextlib.suppress(Exception):
            files = {im['id']: im['file_name'] for im in load_coco(split)['images']}
            img_examples = [[str(split_dir(split) / 'images' / files[i])] for i in sample_ids(split)]
    videos = sample_videos()
    chips = ''.join(f'<span>{demo_label(n)}</span>' for n in mains) + f'<span>{len(choices)} models</span><span>VisDrone2019</span>'

    with gr.Blocks(title='SkyScout') as app:
        gr.HTML(f'<div class="sk-header"><h1>SkyScout</h1><p>Small-object detection in drone images: fine-tuned YOLO (CNN) '
                f'vs D-FINE (transformer). Select one or more models, run them on a photo or a video, and compare them side by side.</p>'
                f'<div class="sk-chips">{chips}</div></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=340, elem_classes='sk-panel'):
                gr.HTML('<div class="sk-step"><b>1</b>Models</div>')
                models = gr.CheckboxGroup([(demo_label(n), n) for n in choices], value=default, show_label=False,
                                          elem_id='sk-models', elem_classes='sk-box')
                gr.HTML('<div class="sk-step"><b>2</b>Confidence</div>'
                        '<div class="sk-desc">Each model starts at its best value, &#8634; puts it back.</div>')
                with gr.Column(elem_id='sk-conf'):
                    same = gr.Checkbox(value=False, label='Same value for all models')
                    shared = gr.Slider(0.05, 0.95, value=best_conf(default[0]), step=0.01, label='All models', visible=False)
                    sliders = [gr.Slider(0.05, 0.95, value=best_conf(n), step=0.01, label=short_label(n), visible=n in default)
                               for n in choices]
                    gr.HTML('<div class="sk-scale2"><div class="bar"></div><div class="ends">'
                            '<span>&larr; more boxes, more false alarms</span><span>fewer, surer boxes &rarr;</span></div></div>')
                gr.HTML('<div class="sk-step"><b>3</b>Tiled inference (SAHI)</div>'
                        '<div class="sk-desc">Splits the image into zoomed-in tiles so tiny objects get found. '
                        'Finds more, but about 3x slower.</div>')
                sahi_mode = gr.Radio(sahi_modes, value='Off', show_label=False, elem_id='sk-sahi', elem_classes='sk-box')
                gr.HTML('<div class="sk-step"><b>4</b>Classes</div>')
                with gr.Group():
                    with gr.Row():
                        all_btn = gr.Button('Select all', size='sm')
                        none_btn = gr.Button('Clear all', size='sm')
                    classes = gr.CheckboxGroup(NAMES, value=NAMES, show_label=False, elem_id='sk-classes')
                table_html = gr.HTML(models_table_html(choices, default))
                card = gr.HTML(selected_table_html(default))
            with gr.Column(scale=3):
                with gr.Tab('Photo'):
                    pstate = gr.State({})
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3):
                            img_in = gr.Image(type='numpy', label='Drone photo', height=340)
                            with gr.Row(elem_classes='sk-actions'):
                                img_btn = gr.Button(RUN, variant='primary', scale=3)
                                img_redo = gr.Button(RERUN, variant='secondary', scale=2)
                            with gr.Group():
                                gr.HTML('<div class="sk-subtitle">Overlay</div>')
                                with gr.Row():
                                    p_high = gr.Checkbox(label='Highlight differences', info='Magenta = only this model found it')
                                    p_sahi = gr.Checkbox(label='Show what SAHI adds', info='Lime = found only with tiles (SAHI Compare)')
                        with gr.Column(scale=2):
                            gr.HTML('<div class="sk-pick">Pick a test-set photo <span>or upload your own on the left</span></div>')
                            if img_examples:
                                gr.Examples(img_examples, inputs=[img_in], label=None, examples_per_page=12)
                    p_info = gr.HTML(f'<div class="sk-sum">Pick a photo and at least one model, then click <b>{RUN}</b>.</div>')
                    p_grid = gr.Image(show_label=False, interactive=False, buttons=['fullscreen', 'download'])
                    p_stats = gr.HTML()
                    p_table = gr.HTML()
                with gr.Tab('Video'):
                    vstate = gr.State({})
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3):
                            vid_in = gr.Video(label='Drone video', height=340, elem_classes='sk-sync')
                            with gr.Row(elem_classes='sk-actions'):
                                vid_btn = gr.Button(RUN, variant='primary', scale=3)
                                vid_redo = gr.Button(RERUN, variant='secondary', scale=2)
                            with gr.Group():
                                gr.HTML('<div class="sk-subtitle">Overlay</div>')
                                with gr.Row():
                                    v_high = gr.Checkbox(label='Highlight differences', info='Magenta = only this model found it')
                                    v_sahi = gr.Checkbox(label='Show what SAHI adds', info='Lime = found only with tiles (SAHI Compare)')
                        with gr.Column(scale=2):
                            gr.HTML('<div class="sk-pick">Pick a sample video <span>or upload your own on the left</span></div>')
                            if videos:
                                gr.Examples([[str(v)] for v in videos], inputs=[vid_in], label=None)
                    v_info = gr.HTML(f'<div class="sk-sum">Pick a video and at least one model, then click <b>{RUN}</b>. At most {limit} frames are used.</div>')
                    vid_out = gr.Video(show_label=False, interactive=False, elem_classes='sk-sync', buttons=['download'])
                    v_stats = gr.HTML()
                    with gr.Row(equal_height=False):
                        v_table = gr.HTML()
                        v_plot = gr.LinePlot(x='time_s', y='count', color='run', label='Objects per frame',
                                             x_title='Time (s)', y_title='Count')

        conf_in = [same, shared] + sliders
        photo_view_in = [img_in, pstate, models, sahi_mode, classes, p_high, p_sahi] + conf_in
        photo_view_out = [p_grid, p_stats, p_table, p_info]
        photo_in = [img_in, models, sahi_mode, classes, p_high, p_sahi, pstate] + conf_in
        video_view_in = [vid_in, vstate, models, sahi_mode, classes, v_high, v_sahi] + conf_in
        video_view_out = [vid_out, v_stats, v_table, v_plot, v_info]
        video_in = [vid_in, models, sahi_mode, classes, v_high, v_sahi, vstate] + conf_in

        def show_sliders(sel, same_):
            return [gr.update(visible=bool(same_))] + [gr.update(visible=(not same_) and n in (sel or [])) for n in choices]

        models.change(lambda sel: (models_table_html(choices, sel), selected_table_html(sel)), models, [table_html, card])
        models.change(show_sliders, [models, same], [shared] + sliders)
        same.change(show_sliders, [models, same], [shared] + sliders)
        all_btn.click(lambda: NAMES, None, classes)
        none_btn.click(lambda: [], None, classes)
        def photo_go(*a, progress=gr.Progress()):
            return on_photo(False, *a, progress=progress)

        def photo_redo(*a, progress=gr.Progress()):
            return on_photo(True, *a, progress=progress)

        def video_go(*a, progress=gr.Progress()):
            return on_video(False, *a, progress=progress)

        def video_redo(*a, progress=gr.Progress()):
            return on_video(True, *a, progress=progress)

        img_btn.click(photo_go, photo_in, [pstate] + photo_view_out)
        img_redo.click(photo_redo, photo_in, [pstate] + photo_view_out)
        vid_btn.click(video_go, video_in, [vstate] + video_view_out)
        vid_redo.click(video_redo, video_in, [vstate] + video_view_out)
        # any change of settings shows saved results right away (or asks to run), nothing is detected again
        for comp in (models, sahi_mode, classes, p_high, p_sahi, same):
            comp.change(photo_view, photo_view_in, photo_view_out)
        for comp in (models, sahi_mode, classes, v_high, v_sahi, same):
            comp.change(video_view, video_view_in, video_view_out)
        for s in [shared] + sliders:
            s.release(photo_view, photo_view_in, photo_view_out)
            s.release(video_view, video_view_in, video_view_out)
    share = (PROFILE == 'colab') if share is None else share
    # running the cell again in a notebook: close the old app so the port is free
    if _DEMO:
        with contextlib.suppress(Exception):
            _DEMO.pop().close()
    _DEMO.append(app)
    theme = gr.themes.Soft(primary_hue='indigo', secondary_hue='cyan', neutral_hue='slate', radius_size='lg',
                           font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif'])
    # plain titles and a light tint for selected choices instead of solid purple chips
    theme = theme.set(block_title_background_fill='none', block_title_padding='0', block_title_text_color='*body_text_color',
                      block_title_text_color_dark='*body_text_color', block_title_text_weight='500',
                      checkbox_label_background_fill_selected='*primary_50', checkbox_label_text_color_selected='*primary_700',
                      checkbox_label_border_color_selected='*primary_300', checkbox_label_background_fill_selected_dark='*primary_950',
                      checkbox_label_text_color_selected_dark='*primary_100', checkbox_label_border_color_selected_dark='*primary_500',
                      checkbox_label_shadow='none')
    # Recommended: on the server keep the default address and open it through an SSH tunnel
    # badge and architecture tag for each model in the list, in list order
    model_css = ''.join(f'#sk-models label:nth-child({i + 1}) span::before {{content: "{b}"; background: {c}}}\n'
                        f'#sk-models label:nth-child({i + 1}) span::after {{content: "{t}"}}\n'
                        for i, (b, c, t) in enumerate(map(model_badge, choices)))
    return app.launch(share=share, server_port=dc['server_port'], theme=theme, css=DEMO_CSS + model_css, head=SYNC_JS,
                      allowed_paths=[str(data_dir()), str(DOWNLOADS / 'samples'), str(SAMPLES), str(RESULTS)])


# Command line

def main(argv=None):
    p = argparse.ArgumentParser(description='SkyScout pipeline (settings in config.yaml)')
    p.add_argument('command', choices=['status', 'prepare', 'summary', 'time', 'train', 'eval', 'run', 'sahi',
                                        'latency', 'all', 'report', 'compare', 'samples', 'videos', 'pack', 'fetch', 'demo'])
    p.add_argument('names', nargs='*', help='experiment names from config.yaml')
    p.add_argument('--split', help='val or test (default from config)')
    p.add_argument('--sahi', action='store_true', help='evaluate with tiled inference')
    p.add_argument('--redo', action='store_true', help='start again instead of resuming or skipping')
    p.add_argument('--anywhere', action='store_true', help='ignore run_on in config.yaml')
    a = p.parse_args(argv)
    print(f'SkyScout | profile: {PROFILE} | project: {ROOT}')
    if a.command == 'status':
        show_status()
    elif a.command == 'prepare':
        prepare_dataset()
    elif a.command == 'summary':
        dataset_summary()
    elif a.command == 'all':
        run_all()
    elif a.command == 'sahi':
        run_sahi(a.redo)
    elif a.command == 'latency':
        benchmark_latency(a.redo)
    elif a.command == 'report':
        make_report()
    elif a.command == 'compare':
        make_comparisons(a.split)
    elif a.command == 'samples':
        export_samples(a.split)
    elif a.command == 'videos':
        export_video_samples(a.names[0] if a.names else None)
    elif a.command == 'pack':
        pack_models()
    elif a.command == 'fetch':
        fetch_models(a.names[0] if a.names else None)
    elif a.command == 'demo':
        launch_demo(a.names[0] if a.names else None)
    else:
        if not a.names:
            p.error(f'{a.command} needs at least one experiment name')
        for n in a.names:
            if a.command == 'time':
                time_epoch(n, redo=a.redo)
            elif a.command == 'train':
                run_step(f'train_{n}', train, n, redo=a.redo)
            elif a.command == 'eval':
                split = a.split or CFG['evaluation']['report_split']
                step = f'{"sahi" if a.sahi else "eval"}_{n}' + ('' if a.sahi else f'_{split}')
                run_step(step, evaluate, n, split, sahi=a.sahi, redo=a.redo)
            elif a.command == 'run':
                run_experiment(n, redo=a.redo, anywhere=a.anywhere)


if __name__ == '__main__':
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        code = 130
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 0
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    # TensorFlow and PyTorch threads can block a normal exit, everything is saved by now
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
