#!/usr/bin/env python
"""
Standard class-level unlearning on CIFAR-100, every class forgotten once.

In each run one class is the forget class and the other 99 classes are the retain set; every one of the 100
classes is the forget class once, and the results are averaged over the 100 runs (mean, variance, std).

Pipeline
    Stage 1   CLIP ViT-B/32 + LoRA on both encoders, CLIP InfoNCE on (image, "a photo of <class>"), Adam lr 1e-5,
              batch 32, seed 0, STAGE1_EPOCHS epochs over the 50,000 training images (suno.stage1.train_stage1).
    Unlearn   from the Stage-1 model, for every (forget class, method):
                ga, graddiff, kl, emmn, cliperase   CLIPErase protocol (cliperase_protocol.py: CLIPErase App. A.3,
                                                    20 epochs, batch 16, Adam lr 1e-6, full fine-tuning in float32)
                fisher, suno_p                      SUNO-paper definitions (suno/, baselines/), unchanged
                original                            the Stage-1 model itself (evaluated once; it does not depend on
                                                    the forget class)
    Evaluate  100-way zero-shot classification over "a photo of <class>" on the CIFAR-100 test set:
              A_f = accuracy on the forget class's 100 test images, A_r = accuracy on the other 9,900 test images.

Multi-GPU / multi-node: every worker process (one per GPU, on any node and in any Slurm job) takes tasks from a
queue on the shared filesystem: a task is claimed by creating <out>/claims/<task> with O_EXCL; results are appended
to <out>/results/<worker>.jsonl. Finished tasks are skipped, so workers can be added or restarted at any time.
A worker refreshes its claim every minute while the task runs; a claim not refreshed for STALE_CLAIM_SEC (its worker
died: time limit, scancel, node failure) is taken over. A failed task releases its claim so another worker retries
it; a worker exits after MAX_CONSECUTIVE_FAILURES failures in a row (e.g. a broken GPU). Workers keep polling until
every task is finished, so tasks of dead workers are always picked up while any worker is alive.

    python scripts/cifar_unlearn.py stage1 [--init_lora PATH]     Stage-1 model -> <out>/stage1.pt
    python scripts/cifar_unlearn.py work --worker NAME            one worker (one GPU)
    python scripts/cifar_unlearn.py status                        progress
    python scripts/cifar_unlearn.py table                         <out>/summary.md, per_class.csv, results.json
Launch: slurm/cifar_unlearn.sbatch (one worker per GPU of the allocation, any partition / number of nodes).
"""

import argparse
import glob
import json
import os
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # repository root (suno/, baselines/, evaluation/, data/)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)                           # cliperase_protocol.py

import numpy as np  # noqa: E402

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 0
STAGE1_EPOCHS = 4
STAGE1_LR, STAGE1_BATCH = 1e-5, 32
METHODS = ["original", "ga", "graddiff", "kl", "emmn", "cliperase", "fisher", "suno_p"]
LONGEST_FIRST = ["emmn", "kl", "graddiff", "ga", "cliperase", "suno_p", "fisher"]   # queue order
DISPLAY = {"original": f"Original (Stage 1, {STAGE1_EPOCHS} ep)", "ga": "GA", "graddiff": "GradDiff",
           "kl": "KL Minimization", "emmn": "EMMN", "cliperase": "CLIPErase", "fisher": "Fisher (SUNO def.)",
           "suno_p": "SUNO-P"}
STALE_CLAIM_SEC = 15 * 60           # claim not refreshed for this long -> its worker is dead
HEARTBEAT_SEC = 60
MAX_CONSECUTIVE_FAILURES = 3
STAGE1_WAIT_SEC = 45 * 60
DEFAULT_OUT = os.path.join(ROOT, "outputs", "cifar100_all")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["stage1", "work", "status", "table"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--worker", default=None, help="worker name (default: host_pid)")
    ap.add_argument("--init_lora", default=None,
                    help="stage1: build the Stage-1 model from a LoRA checkpoint of the same recipe instead of "
                         "training")
    ap.add_argument("--classes", nargs="+", default=None, help="subset of forget classes (default: all 100)")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--num_workers", type=int, default=4, help="DataLoader workers per process")
    ap.add_argument("--smoke", action="store_true", help="tiny data, 2 steps per loop (numbers meaningless)")
    a = ap.parse_args()
    bad = [m for m in a.methods if m not in METHODS]
    if bad:
        ap.error(f"unknown methods {bad}; choose from {METHODS}")
    return a


# ============================================================
# DATA AND TASKS
# ============================================================

def load_data(a):
    from suno import utils as U
    from suno.data import Cifar100, make_transform
    U.set_smoke(a.smoke)
    U.set_num_workers(0 if a.smoke else a.num_workers)
    tfm = make_transform()
    tr, te = Cifar100(True, tfm), Cifar100(False, tfm)
    tr_sub, te_sub = np.arange(len(tr)), np.arange(len(te))
    if a.smoke:   # 20 train / 5 test images per class
        tr_sub = np.concatenate([np.where(tr.targets == c)[0][:20] for c in range(100)])
        te_sub = np.concatenate([np.where(te.targets == c)[0][:5] for c in range(100)])
    return tr, te, tr_sub, te_sub


def forget_classes(a, ds):
    classes = [c.replace("_", " ") for c in a.classes] if a.classes else list(ds.classes)
    unknown = [c for c in classes if c not in ds.class_to_idx]
    if unknown:
        raise ValueError(f"unknown CIFAR-100 classes {unknown}")
    return classes


def task_list(a, classes):
    """('original', None) once, then (method, class) longest method first, so the slow tasks start early."""
    tasks = [("original", None)] if "original" in a.methods else []
    tasks += [(m, c) for m in LONGEST_FIRST if m in a.methods for c in classes]
    return tasks


def task_key(method, cls):
    return method if cls is None else f"{method}__{cls.replace(' ', '_')}"


# ============================================================
# TASK QUEUE ON THE SHARED FILESYSTEM
# ============================================================

class Queue:
    def __init__(self, out, worker):
        self.out, self.worker = out, worker
        self.claims = os.path.join(out, "claims")
        self.results = os.path.join(out, "results")
        os.makedirs(self.claims, exist_ok=True)
        os.makedirs(self.results, exist_ok=True)
        self.path = os.path.join(self.results, f"{worker}.jsonl")

    def finished(self):
        return {r["task"] for r in read_results(self.out)}

    def claim(self, key):
        path = os.path.join(self.claims, key)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stale = time.time() - os.path.getmtime(path) > STALE_CLAIM_SEC
            except FileNotFoundError:
                return False
            if not stale:
                return False
            os.utime(path)          # take over a claim whose worker died without a result
            return True
        os.write(fd, f"{self.worker} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        os.close(fd)
        return True

    def release(self, key):
        try:
            os.remove(os.path.join(self.claims, key))
        except FileNotFoundError:
            pass

    def heartbeat(self, key):
        """Context manager: touches the claim every HEARTBEAT_SEC while the task runs."""
        import contextlib
        import threading
        path = os.path.join(self.claims, key)

        @contextlib.contextmanager
        def beat():
            stop = threading.Event()

            def run():
                while not stop.wait(HEARTBEAT_SEC):
                    try:
                        os.utime(path)
                    except OSError:
                        pass
            t = threading.Thread(target=run, daemon=True)
            t.start()
            try:
                yield
            finally:
                stop.set()
                t.join()
        return beat()

    def pending(self, keys):
        """Keys neither finished nor held by a live claim."""
        done = self.finished()
        out = []
        for k in keys:
            if k in done:
                continue
            p = os.path.join(self.claims, k)
            try:
                if time.time() - os.path.getmtime(p) <= STALE_CLAIM_SEC:
                    continue
            except FileNotFoundError:
                pass
            out.append(k)
        return out, done

    def add(self, records):
        with open(self.path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in records))


def read_results(out):
    """Every result record (several workers may in rare races run the same task: keep the first)."""
    seen, recs = set(), []
    for p in sorted(glob.glob(os.path.join(out, "results", "*.jsonl"))):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = (r["task"], r["forget"])
            if k not in seen:
                seen.add(k)
                recs.append(r)
    return recs


# ============================================================
# PHASES
# ============================================================

def stage1_path(a):
    return os.path.join(a.out, "stage1_smoke.pt" if a.smoke else "stage1.pt")


def phase_stage1(a):
    import torch
    path = stage1_path(a)
    if os.path.exists(path):
        print(f"Stage 1 already at {path}")
        return
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.init_lora:
        # optional: the LoRA weights of a run of the same Stage-1 recipe (suno.stage1.train_stage1, same seeding,
        # data order and optimiser) saved after STAGE1_EPOCHS epochs; equivalent to training Stage 1 here.
        from suno.model import fresh_model
        model = fresh_model()
        missing, unexpected = model.load_state_dict(torch.load(a.init_lora, map_location="cpu"), strict=False)
        assert not unexpected and not [k for k in missing if "lora_" in k], f"{a.init_lora}: not a full LoRA state"
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        how = f"built from {a.init_lora}"
    else:
        from suno.stage1 import train_stage1
        tr, _, tr_sub, _ = load_data(a)
        state = train_stage1(tr, tr_sub, SEED, 1 if a.smoke else STAGE1_EPOCHS, print, lr=STAGE1_LR,
                             batch=STAGE1_BATCH)
        how = f"trained {STAGE1_EPOCHS} epochs"
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    with open(os.path.join(a.out, "stage1.json"), "w") as f:
        json.dump({"epochs": STAGE1_EPOCHS, "lr": STAGE1_LR, "batch": STAGE1_BATCH, "seed": SEED, "how": how}, f)
    print(f"Stage 1 {how} -> {path} ({time.time() - t0:.0f}s)")


def run_task(method, cls, state, tr, te, tr_sub, te_sub, log):
    """Train + evaluate one task; returns its result records."""
    import torch
    import cliperase_protocol as P
    from evaluation.accuracy import cifar_correct, cifar_split
    from suno.model import model_from_state
    if method == "original":            # one evaluation serves every forget class
        model = model_from_state(state)
        correct = cifar_correct(model, te, te_sub)
        y = te.targets[te_sub]
        recs = []
        for c in te.classes:
            f = y == te.class_to_idx[c]
            recs.append({"forget": c, "A_f": float(correct[f].mean()), "A_r": float(correct[~f].mean())})
    else:
        f_idx, r_idx, te_f, te_r = cifar_split(tr, te, cls, tr_sub, te_sub)
        model = P.build_and_train(method, state, tr, f_idx, r_idx, SEED, cls, log)
        correct_f, correct_r = cifar_correct(model, te, te_f), cifar_correct(model, te, te_r)
        recs = [{"forget": cls, "A_f": float(correct_f.mean()), "A_r": float(correct_r.mean()),
                 "n_forget_train": int(len(f_idx)), "n_retain_train": int(len(r_idx))}]
    del model
    torch.cuda.empty_cache()
    return recs


def phase_work(a):
    import torch
    from suno import utils as U
    worker = a.worker or f"{socket.gethostname()}_{os.getpid()}"
    q = Queue(a.out, worker)
    log = U.Logger(os.path.join(a.out, "logs", f"{worker}.txt"))
    t_wait = time.time()
    while not os.path.exists(stage1_path(a)):
        if time.time() - t_wait > STAGE1_WAIT_SEC:
            log(f"no Stage-1 model at {stage1_path(a)} after {STAGE1_WAIT_SEC // 60} min: run the stage1 phase "
                "(STAGE1=1 in one job)")
            sys.exit(2)
        time.sleep(15)
    tr, te, tr_sub, te_sub = load_data(a)
    classes = forget_classes(a, tr)
    state = torch.load(stage1_path(a), map_location="cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    log(f"##### worker {worker} on {gpu} | {time.strftime('%Y-%m-%d %H:%M:%S')}" + (" | SMOKE" if a.smoke else ""))
    tasks = {task_key(m, c): (m, c) for m, c in task_list(a, classes)}
    n_done = n_failed = streak = 0
    while True:
        todo, done = q.pending(tasks)
        if len(done & set(tasks)) == len(tasks):
            break
        if not todo:                      # the rest is running elsewhere: wait, take over if a worker dies
            time.sleep(HEARTBEAT_SEC)
            continue
        claimed = False
        for key in todo:
            if key in q.finished() or not q.claim(key):
                continue
            claimed = True
            method, cls = tasks[key]
            log(f"\n--- {DISPLAY[method]}" + (f" | forget {cls}" if cls else " | all classes") + " ---")
            t0 = time.time()
            try:
                with q.heartbeat(key):
                    recs = run_task(method, cls, state, tr, te, tr_sub, te_sub, log)
            except Exception as e:                                        # noqa: BLE001
                n_failed += 1
                streak += 1
                q.release(key)            # another worker retries it
                log(f"  FAILED {key} (released for retry)\n{traceback.format_exc()}")
                if streak >= MAX_CONSECUTIVE_FAILURES or "CUDA" in str(e):
                    log(f"worker {worker}: stopping after {streak} failure(s) in a row / CUDA error")
                    sys.exit(3)
                continue
            streak = 0
            dt = time.time() - t0
            q.add([{"task": key, "method": method, **r, "seed": SEED, "stage1_epochs": STAGE1_EPOCHS, "gpu": gpu,
                    "worker": worker, "smoke": a.smoke, "time_sec": dt} for r in recs])
            n_done += 1
            if method != "original":
                log(f"  {DISPLAY[method]:<22} forget {cls:<14} A_f={recs[0]['A_f']:.4f}  A_r={recs[0]['A_r']:.4f}  "
                    f"({dt:.0f}s on {gpu})")
        if not claimed:
            time.sleep(5)
    log(f"\nworker {worker}: {n_done} task(s) done, {n_failed} failed and retried; all tasks finished")


def all_classes():
    """The 100 CIFAR-100 classes in torchvision order (stdlib only; used by status, no dataset loading)."""
    import importlib.util
    p = os.path.join(ROOT, "data", "cifar100", "synthetic_homonym.py")
    spec = importlib.util.spec_from_file_location("synthetic_homonym", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return [c.replace("_", " ") for c in m.CIFAR100_CLASSES]


def phase_status(a):
    classes = [c.replace("_", " ") for c in a.classes] if a.classes else all_classes()
    tasks = task_list(a, classes)
    done = {r["task"] for r in read_results(a.out)}
    claimed = {os.path.basename(p) for p in glob.glob(os.path.join(a.out, "claims", "*"))}
    print(f"{len([t for t in tasks if task_key(*t) in done])}/{len(tasks)} tasks done, "
          f"{len(claimed - done)} running")
    for m in a.methods:
        mt = [t for t in tasks if t[0] == m]
        print(f"  {DISPLAY[m]:<24} {len([t for t in mt if task_key(*t) in done])}/{len(mt)}")


def write_atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def phase_table(a):
    recs = [r for r in read_results(a.out) if r["method"] in a.methods]
    classes = sorted({r["forget"] for r in recs if r["method"] == "original"}) or \
        sorted({r["forget"] for r in recs})
    if a.classes:
        classes = [c.replace("_", " ") for c in a.classes]
    by = {(r["method"], r["forget"]): r for r in recs}
    rows, summary = [], {}
    for m in a.methods:
        have = [c for c in classes if (m, c) in by]
        if not have:
            continue
        af = 100 * np.array([by[m, c]["A_f"] for c in have])
        ar = 100 * np.array([by[m, c]["A_r"] for c in have])
        summary[m] = {"n": len(have), "A_f_mean": af.mean(), "A_f_var": af.var(), "A_f_std": af.std(),
                      "A_r_mean": ar.mean(), "A_r_var": ar.var(), "A_r_std": ar.std()}
        s = summary[m]
        rows.append(f"| {DISPLAY[m]} | {s['n']} | {s['A_f_mean']:.2f} | {s['A_f_var']:.2f} | {s['A_f_std']:.2f} | "
                    f"{s['A_r_mean']:.2f} | {s['A_r_var']:.2f} | {s['A_r_std']:.2f} |")
    md = (f"CIFAR-100 class unlearning, every class forgotten once ({len(classes)} forget classes); Stage 1 = "
          f"{STAGE1_EPOCHS} epochs; seed {SEED}; zero-shot prediction (100-way). Accuracies in %; mean, variance "
          "(%², population variance) and std over the forget classes. A_f on the forget class's test images, A_r on the other 99 "
          "classes'.\n\n"
          "| Method | runs | mean A_f ↓ | var A_f | std A_f | mean A_r ↑ | var A_r | std A_r |\n"
          "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    missing = [f"{m}:{c}" for m in a.methods for c in classes if (m, c) not in by]
    if missing:
        md += f"\nmissing {len(missing)} run(s): {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}\n"
    write_atomic(os.path.join(a.out, "summary.md"), md)
    with open(os.path.join(a.out, "per_class.csv.tmp"), "w") as f:
        ms = [m for m in a.methods if m in summary]
        f.write("forget_class," + ",".join(f"{m}_A_f,{m}_A_r" for m in ms) + "\n")
        for c in classes:
            f.write(c + "," + ",".join(f"{100 * by[m, c]['A_f']:.2f},{100 * by[m, c]['A_r']:.2f}" if (m, c) in by
                                       else "," for m in ms) + "\n")
    os.replace(os.path.join(a.out, "per_class.csv.tmp"), os.path.join(a.out, "per_class.csv"))
    write_atomic(os.path.join(a.out, "results.json"), json.dumps(
        {"stage1_epochs": STAGE1_EPOCHS, "seed": SEED, "classes": classes, "summary": summary, "runs": recs},
        indent=1, default=float))
    print(md)


if __name__ == "__main__":
    args = parse()
    if args.smoke and args.out == DEFAULT_OUT:
        args.out = DEFAULT_OUT + "_smoke"
    {"stage1": phase_stage1, "work": phase_work, "status": phase_status, "table": phase_table}[args.phase](args)
