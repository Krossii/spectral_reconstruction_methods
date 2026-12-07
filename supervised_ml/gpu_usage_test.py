"""
Test whether the training in supervisedml.py is slowed down by waiting for data,
or by something else. 

For on-the-fly data (train_data_creation.py) use:
    python gpu_usage_test.py --generator train_data_creation --nt 100 --omega-max 2 --tau-max 10
(run it once with the old and once with the new generator module to see the difference).

It imports `supervisedml` from the current directory (use --module to test another
file, e.g. the original and the patched version one after the other).

Phases
  A  input pipeline alone (no model)                       -> how fast can batches be produced?
  B  train_step on ONE cached batch, no pipeline           -> GPU-only speed (nothing to wait for)
  C  train_step fed by the real tf.data pipeline           -> if C ~= B, data is NOT the bottleneck
  D  the module's own trainer.train() (what you really run)-> compare with the GPU-only floor
While each phase runs, `nvidia-smi` is sampled for the utilization of every GPU.
(utilization.gpu = % of the time at least one kernel was running; it says nothing
about how well the SMs are used, but it does show idle gaps and idle GPUs.)
"""
import argparse, importlib, os, shutil, subprocess, threading, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf


class GpuSampler:
    """Polls nvidia-smi in a background thread; silently does nothing if it is not available."""
    CMD = ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"]

    def __init__(self):
        self.ok = shutil.which("nvidia-smi") is not None
        self.samples, self._stop, self._t = {}, threading.Event(), None

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(self.CMD, capture_output=True, text=True, timeout=5).stdout
                for line in out.strip().splitlines():
                    idx, util = [s.strip() for s in line.split(",")]
                    self.samples.setdefault(int(idx), []).append(float(util))
            except Exception:
                pass
            self._stop.wait(0.1)

    def start(self):
        self.samples, self._stop = {}, threading.Event()
        if self.ok:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()

    def stop(self):
        if self.ok and self._t:
            self._stop.set(); self._t.join()
        return {i: float(np.mean(v)) for i, v in self.samples.items() if v}


def phase(name, sampler, fn):
    sampler.start()
    t0 = time.perf_counter()
    result = fn()
    dt = time.perf_counter() - t0
    util = sampler.stop()
    u = "  ".join(f"GPU{i}: {v:5.1f}%" for i, v in sorted(util.items())) if util else "(no nvidia-smi)"
    print(f"  [{name}] {dt:7.2f} s   utilization  {u}")
    return result, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="supervisedml")
    ap.add_argument("--train-file", help="pre-generated training file (file mode)")
    ap.add_argument("--val-file", help="pre-generated validation file (file mode)")
    ap.add_argument("--generator", help="module providing OnTheFlySpectralDataGenerator (e.g. train_data_creation); "
                    "data is then generated on the fly instead of read from files")
    ap.add_argument("--spe", type=int, default=20, help="steps per epoch in generator mode")
    ap.add_argument("--tau-max", type=float, default=10.0, help="generator mode: tau grid is linspace(0, tau_max, nt)")
    ap.add_argument("--nt", type=int, default=36)
    ap.add_argument("--omega-points", type=int, default=500)
    ap.add_argument("--omega-max", type=float, default=10.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=50, help="steps per repeat for phases B and C")
    ap.add_argument("--repeats", type=int, default=5, help="repeats for B and C (median is reported)")
    ap.add_argument("--epochs", type=int, default=5, help="epochs for phase D")
    a = ap.parse_args()

    M = importlib.import_module(a.module)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"module: {a.module}   visible GPUs: {len(gpus)}   batch size: {a.batch_size}")
    if len(gpus) > 1:
        print("  note: without tf.distribute, TensorFlow puts all ops on GPU:0 - the others stay idle.")

    # ---------- build everything exactly like supervisedFit.fitCorrelator ----------
    omega = np.linspace(0, a.omega_max, a.omega_points)
    arrays_to_ds = lambda f, c, n: tf.data.Dataset.from_tensor_slices(
        (np.asarray(f, np.float32), np.asarray(c, np.float32), np.asarray(n, np.float32)))
    if a.generator:
        G = importlib.import_module(a.generator)
        gen = G.OnTheFlySpectralDataGenerator(np.linspace(0, a.tau_max, a.nt), omega)
        kernel, dw = gen.kernel, gen.delta_omega
        train_ds = (gen.as_tf_dataset(a.batch_size).take(a.spe)
                    .apply(tf.data.experimental.assert_cardinality(a.spe)).prefetch(tf.data.AUTOTUNE))
        v = gen.sample_fixed_set(256, seed=123)
        val_ds = arrays_to_ds([d["fct"] for d in v], [d["corr"] for d in v], [d["noise"] for d in v]).batch(a.batch_size)
        print(f"data source: on-the-fly generator '{a.generator}'")
    else:
        assert a.train_file and a.val_file, "give --train-file and --val-file, or --generator"
        x = np.arange(a.nt).astype(float)
        kernel = M.KL_kernel_Omega(M.KL_kernel_Position_FiniteT, x, omega, args=(1 / a.nt,))
        dw = omega[1] - omega[0]
        def load(path):
            raw = np.load(path, allow_pickle=True)
            return arrays_to_ds([d["fct"] for d in raw], [d["corr"] for d in raw], [d["noise"] for d in raw])
        train_ds = load(a.train_file).shuffle(100000).batch(a.batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds = load(a.val_file).batch(a.batch_size).prefetch(tf.data.AUTOTUNE)
    tf.keras.utils.set_random_seed(0)
    model = M.SupervisedNN(num_output_nodes=len(omega))
    lossCalc = M.LossCalculator(model=model, kernel=kernel, delomega=dw, std=np.ones(a.nt))
    lossCalc.lambda_s.assign(1e-5); lossCalc.lambda_l2.assign(1e-8)
    opt = tf.keras.optimizers.Adam(1e-4)
    trainer = M.networkTrainer(model, opt, lossCalc)   # module defaults, i.e. what you get when you run it
    spe_t, spe_v = len(train_ds), len(val_ds)
    cached = next(iter(train_ds))
    X, y, z = cached
    model(y)
    print(f"  steps per epoch: {spe_t} train + {spe_v} validation;  model parameters: {model.count_params()/1e6:.1f} M\n")

    # warm-up: trace every batch shape once so tracing time is not measured
    for X_, y_, z_ in train_ds: trainer.train_step(corr=y_, err=z_, rho_true=X_)
    for X_, y_, z_ in val_ds: trainer.test_step(corr=y_, err=z_, rho_true=X_)
    float(trainer.train_step(corr=y, err=z, rho_true=X)[0])
    sampler = GpuSampler()
    print("Phases:")

    # ---------- A: input pipeline alone ----------
    def A():
        for _ in range(20):
            for _b in train_ds: pass
    _, dt = phase("A  pipeline only          ", sampler, A)
    t_A = dt / (20 * spe_t)

    # ---------- B: cached batch, a single sync at the very end ----------
    def B():
        out = []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            for _ in range(a.steps):
                l = trainer.train_step(corr=y, err=z, rho_true=X)[0]
            float(l)
            out.append((time.perf_counter() - t0) / a.steps)
        return out
    rep, _ = phase("B  GPU only (cached batch)", sampler, B)
    t_B = float(np.median(rep))

    # ---------- C: real pipeline, a single sync at the end ----------
    def C():
        out = []
        for _ in range(a.repeats):
            t0, n = time.perf_counter(), 0
            while n < a.steps:
                for X_, y_, z_ in train_ds:
                    l = trainer.train_step(corr=y_, err=z_, rho_true=X_)[0]
                    n += 1
                    if n >= a.steps: break
            float(l)
            out.append((time.perf_counter() - t0) / a.steps)
        return out
    rep, _ = phase("C  real pipeline          ", sampler, C)
    t_C = float(np.median(rep))

    # validation floor
    t0 = time.perf_counter()
    for _ in range(a.steps):
        l = trainer.test_step(corr=y, err=z, rho_true=X)[0]
    float(l)
    t_Bv = (time.perf_counter() - t0) / a.steps

    # ---------- D: the module's own training loop ----------
    _, dt = phase("D  module's trainer.train()", sampler, lambda: trainer.train(a.epochs, train_ds, val_ds))
    t_D = dt / a.epochs

    # ---------- summary ----------
    floor = spe_t * t_B + spe_v * t_Bv
    print("\nResults")
    print(f"  A  pipeline alone          : {t_A*1e3:8.2f} ms / batch")
    print(f"  B  GPU only, cached batch  : {t_B*1e3:8.2f} ms / step      <- the real cost of one training step")
    print(f"  C  with real pipeline      : {t_C*1e3:8.2f} ms / step      ({(t_C/t_B-1)*100:+.1f}% vs B)")
    print(f"  D  your loop, per epoch    : {t_D*1e3:8.1f} ms            vs {floor*1e3:.1f} ms of pure GPU work")
    print(f"     -> only ~{min(floor/t_D,1)*100:.0f}% of each epoch is spent on GPU computation; "
          f"~{max(t_D-floor,0)*1e3:.0f} ms/epoch is host overhead.")
    print("\nVerdict on 'the network waits for data creation':")
    if t_C > 1.15 * t_B:
        print(f"  SUPPORTED - feeding real batches makes a step {(t_C/t_B-1)*100:.0f}% slower than reusing one cached batch:")
        print(f"  the data pipeline ({t_A*1e3:.1f} ms/batch) is a bottleneck. Make data generation cheaper or run it in parallel.")
    elif t_A < 0.25 * t_B:
        print(f"  NOT SUPPORTED - a batch is produced in {t_A*1e3:.2f} ms but a training step takes {t_B*1e3:.2f} ms,")
        print("  and prefetch overlaps the two, so the GPU never has to wait for data.")
    else:
        print("  NOT CLEARLY SUPPORTED - real batches add <15% to a step, but the pipeline is not much faster than a step,")
        print("  so it has little headroom (a faster GPU or bigger model would expose it).")


if __name__ == "__main__":
    main()
