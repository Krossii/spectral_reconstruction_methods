"""
train_data_creation.py

Streaming (on-the-fly) mock-data generator for the spectral-reconstruction
supervised network, following the training strategy of
Kades et al., "Spectral Reconstruction with Deep Neural Networks"
(arXiv:1905.04305), Section III A and Appendix C:

  - (A, M, Gamma) of every Breit-Wigner peak are drawn uniformly from the
    bounds in `ParameterVolume` for EVERY batch (no fixed dataset on disk).
  - The number of peaks per sample is drawn uniformly from 1..n_bw_max.
  - Noise is a fresh draw per sample per batch.

Physics is identical to mock_data_generator.py (Breit-Wigner, no correlated noise):

  rho(w)/w = 4 A Gamma / ( 4 Gamma^2 w^2 + (Gamma^2 + M^2 - w^2)^2 )
  G(tau)   = int_0^inf dw K(w, tau) rho(w),            tau = 0 .. Nt-1

  kernel_type 0 (zero T):   K = exp(-w tau) + exp(-w (Nt - tau))
  kernel_type 1 (finite T): K = cosh(w (tau - Nt/2)) / sinh(w Nt / 2)

  Noise (NoiseType "u" of the mock generator, noise_ampl = 10^-noise_level, 0 for 99):
      G_noisy(tau) = G(tau) + N(0, sigma(tau)),
      sigma(tau)   = noise_ampl * G(tau) * (tau' + 1),   tau' = min(tau, Nt - tau)
  The noise is symmetrised in tau exactly like `symmetrize_jackknifes_in_tau`.
  With n_jacks > 1 the returned correlator / error are the jackknife mean and
  jackknife error of `error_and_mean_from_jackknifes`; with n_jacks = 1 (default)
  the correlator is one noisy realisation and sigma is the true noise width.

Speed: all sampling (parameters, mass-ordering rejection, BW evaluation, kernel
matmul, noise) happens inside one compiled tf.function on the default device
(the GPU, if TensorFlow sees one). `batches()` yields tensors that never leave
the GPU. Computation is done in float64 (so the GPU's TF32 matmul mode cannot
degrade the correlator to ~1e-3 accuracy) and cast to float32 on output.
"""

import numpy as np
import tensorflow as tf
from dataclasses import dataclass
from typing import Tuple, List, Dict, Iterator


# ---------------------------------------------------------------------------
# Legacy numpy kernels / helpers (kept so existing imports keep working)
# ---------------------------------------------------------------------------

def KL_kernel_Position_Vacuum(Position, Omega, Nt=None):
    """Zero-T kernel exp(-w tau) + exp(-w (Nt - tau)). Nt defaults to len(Position)
    (correct when Position = arange(Nt)); pass Nt explicitly otherwise."""
    if Nt is None:
        Nt = len(Position)
    Position = Position[:, np.newaxis]
    return np.exp(-Omega * Position) + np.exp(-Omega * (Nt - Position))


def KL_kernel_Position_FiniteT(Position, Omega, T):
    Position = Position[:, np.newaxis]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ker = np.cosh(Omega * (Position - 1 / (2 * T))) / np.sinh(Omega / 2 / T)
        ker[np.isnan(ker) & (Position % (1 / T) == 0)] = 1
        ker[np.isnan(ker)] = 0
    return ker


def KL_kernel_Omega(KL, x, Omega, args=[]):
    ret = KL(x, Omega, *args)
    ret[:, Omega == 0] = 1
    ret = Omega * ret
    if len(args) == 0:
        ret[:, Omega == 0] = 0
    else:
        ret[:, Omega == 0] = 2 * args[0]
    return ret


def Di(KL, rhoi, delomega):
    KL = tf.cast(KL, dtype=tf.float32)
    rhoi = tf.cast(rhoi, dtype=tf.float32)
    delomega = tf.cast(delomega, dtype=tf.float32)
    if rhoi.shape.rank == 1:
        rhoi = tf.expand_dims(rhoi, axis=0)
    dis = tf.matmul(KL, rhoi, transpose_b=True)
    dis = tf.transpose(dis)
    dis = dis * delomega
    return dis


def breit_wigner(w: np.ndarray, a: float, m: float, g: float) -> np.ndarray:
    """rho(w). Algebraically identical to w * BW_over_w in mock_data_generator."""
    return 4 * a * g * w / ((m ** 2 + g ** 2 - w ** 2) ** 2 + 4 * g ** 2 * w ** 2)


# ---------------------------------------------------------------------------
# Parameter volume
# ---------------------------------------------------------------------------

@dataclass
class ParameterVolume:
    # The omega grid is compressed from [0, 10] to [0, 2].
    # A scales as s^2 for the Rho Breit-Wigner used below, with s = 0.2.
    A: Tuple[float, float] = (0.004, 0.04)
    M: Tuple[float, float] = (0.1, 0.6)
    Gamma: Tuple[float, float] = (0.02, 0.08)
    delta_M: Tuple[float, float] = (0.0, 0.5)  # min/max mass separation, multi-peak only


VOL_O = ParameterVolume()


# ---------------------------------------------------------------------------
# Streaming generator (GPU)
# ---------------------------------------------------------------------------

def _as_int_seed(seed) -> int:
    """tf.random.Generator needs an int; accept SeedSequence / None / int like numpy does."""
    if seed is None:
        seed = np.random.SeedSequence()
    if isinstance(seed, np.random.SeedSequence):
        return int(seed.generate_state(1, dtype=np.uint64)[0]) >> 1
    return int(seed)

class OnTheFlySpectralDataGenerator:
    """
    Draws fresh (rho, G_noisy, sigma) samples on every call.

    Parameters
    ----------
    Nt : number of (even) lattice points, tau = 0..Nt-1 (lattice units, as in the mock generator)
    omega : uniform grid starting at 0 on which rho is returned / integrated
    noise_level : noise_ampl = 10**-noise_level (99 = no noise), as in the mock generator
    kernel_type : 0 = zero T, 1 = finite T (T = 1/Nt)
    n_jacks : see module docstring
    tail_correction : add int_{omega_max}^inf (Gauss-Legendre in u = 1/w) so the integral
        really runs to infinity as in the mock generator, instead of being truncated
    mass_tries : number of candidate mass tuples per sample for the delta_M rejection
        sampling (original: 100 sequential tries; here evaluated in parallel)
    jit_compile : compile the sampler with XLA (fuses the elementwise work; optional)
    """

    def __init__(
            self,
            Nt: int,
            omega: np.ndarray,
            volume: ParameterVolume = VOL_O,
            n_bw_max: int = 3,
            noise_level: float = 0.01,
            kernel_type: int = 0,
            n_jacks: int = 1,
            seed: int = 0,
            tail_correction: bool = True,
            n_tail_nodes: int = 64,
            mass_tries: int = 100,
            compute_dtype=tf.float64,
            output_dtype=tf.float32,
            jit_compile: bool = False,
            tau=None,
            rho_over_omega: bool = False,
            ):
        if Nt % 2 != 0:
            raise ValueError("Nt must be even (the mock generator's midpoint handling is wrong for odd Nt).")
        omega = np.asarray(omega, dtype=np.float64)
        d_omega = omega[1] - omega[0]
        if omega[0] != 0 or not np.allclose(np.diff(omega), d_omega):
            raise ValueError("omega must be a uniform grid starting at 0.")
        if kernel_type not in (0, 1):
            raise ValueError("kernel_type must be 0 (zero T) or 1 (finite T).")

        self.Nt = Nt
        self.omega = omega
        self.delta_omega = d_omega
        self.volume = volume
        self.n_bw_max = n_bw_max
        self.noise_level = noise_level
        self.noise_ampl = 0.0 if noise_level == 99 else noise_level
        self.kernel_type = kernel_type
        self.n_jacks = n_jacks
        self.seed = seed
        self.tail_correction = tail_correction
        self.n_tail_nodes = n_tail_nodes
        self.mass_tries = mass_tries
        self.dtype = compute_dtype
        self.out_dtype = output_dtype
        tau_in = np.arange(Nt) if tau is None else np.asarray(tau, dtype=np.float64)
        if not np.allclose(tau_in, np.rint(tau_in)) or tau_in.min() < 0 or tau_in.max() > Nt - 1:
            raise ValueError("tau must be integer time slices in [0, Nt-1].")
        self.tau = np.rint(tau_in).astype(np.int64)
        self.rho_over_omega = rho_over_omega

        self.rng = tf.random.Generator.from_seed(_as_int_seed(seed))

        # ---- constants (built once, in float64 on the host, then moved to the device) ----
        n_half = Nt // 2 + 1
        tau_half = np.arange(n_half, dtype=np.float64)

        # Quadrature nodes/weights: trapezoid on the omega grid ...
        wgt = np.full(len(omega), d_omega)
        wgt[0] *= 0.5
        wgt[-1] *= 0.5
        nodes = omega
        # ... plus Gauss-Legendre on u = 1/w in (0, 1/omega_max] for the tail to infinity.
        if tail_correction:
            x, wx = np.polynomial.legendre.leggauss(n_tail_nodes)
            u_max = 1.0 / omega[-1]
            u = 0.5 * u_max * (x + 1.0)
            w_tail = 1.0 / u
            wgt_tail = 0.5 * u_max * wx * w_tail ** 2          # dw = du / u^2
            nodes = np.concatenate([omega, w_tail])
            wgt = np.concatenate([wgt, wgt_tail])
        self.nodes_np = nodes

        # Integrand is written as (rho/w) * (w * K): finite at w = 0 for both kernels.
        num = np.exp(-nodes[:, None] * tau_half[None, :]) \
            + np.exp(-nodes[:, None] * (Nt - tau_half[None, :]))
        if kernel_type == 0:
            w_times_K = nodes[:, None] * num
        else:
            # cosh(w(tau - Nt/2))/sinh(w Nt/2) == num / (1 - exp(-w Nt)), overflow-free
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(nodes > 0, nodes / (-np.expm1(-nodes * Nt)), 1.0 / Nt)
            w_times_K = ratio[:, None] * num
        kernel_w = wgt[:, None] * w_times_K                      # [Nnodes, Nt//2+1]

        # Euler-Maclaurin endpoint correction of the trapezoid rule at w = 0:
        #   + h^2/12 * f'(0),  f = (rho/w) * (w K),  (rho/w)'(0) = 0  =>  f'(0) = (rho/w)(0) * (wK)'(0)
        # (wK)'(0) = K(0) = 2 for the zero-T kernel, 0 for the finite-T kernel (wK = 2/Nt + O(w^2)).
        # It is folded into the weight of the w = 0 node, so it costs nothing at run time.
        if kernel_type == 0:
            kernel_w[0, :] += d_omega ** 2 / 12.0 * 2.0

        idx_full = np.minimum(self.tau, Nt - self.tau)  # tau -> half-range index

        dt = self.dtype
        self._nodes = tf.constant(nodes, dtype=dt)
        self._omega = tf.constant(omega, dtype=dt)
        self._kernel = tf.constant(kernel_w, dtype=dt)
        self._tau_plus1 = tf.constant(tau_half + 1.0, dtype=dt)
        self._idx_full = tf.constant(idx_full, dtype=tf.int32)
        self._n_main = len(omega)

        self._sample = tf.function(self._sample_impl, jit_compile=jit_compile)

    # ------------------------------------------------------------------
    # The sampler: one compiled function, everything stays on the device
    # ------------------------------------------------------------------
    def _sample_impl(self, batch_size: int):
        B, P, K, dt = batch_size, self.n_bw_max, self.mass_tries, self.dtype
        v = self.volume

        def uni(shape, bounds):
            return self.rng.uniform(shape, bounds[0], bounds[1], dtype=dt)

        # number of active peaks, amplitudes, widths
        n_bw = self.rng.uniform([B], 1, P + 1, dtype=tf.int32)
        active = tf.range(P)[None, :] < n_bw[:, None]                   # [B, P]
        amp = uni([B, P], v.A)
        wid = uni([B, P], v.Gamma)

        # masses: K candidate tuples per sample; take the first one that has all active
        # peaks inside [M_min, M_max] (vectorised version of the 100 sequential retries)
        m1 = uni([K, B, 1], v.M)
        sep = uni([K, B, P - 1], v.delta_M)
        cand = tf.concat([m1, m1 + tf.cumsum(sep, axis=-1)], axis=-1)   # [K, B, P]
        inside = (cand >= v.M[0]) & (cand <= v.M[1])
        valid = tf.reduce_all(~active[None] | inside, axis=-1)          # [K, B]
        first = tf.argmax(tf.cast(valid, tf.int32), axis=0)             # first valid (0 if none)
        mass = tf.gather(tf.transpose(cand, [1, 0, 2]), first, batch_dims=1)
        mass = tf.clip_by_value(mass, v.M[0], v.M[1])                   # same fallback as before

        # rho/w = 4 A G / (4 G^2 w^2 + (G^2 + M^2 - w^2)^2), summed over active peaks,
        # evaluated on the omega grid AND on the tail quadrature nodes in one go
        w2 = tf.square(self._nodes)[None, None, :]
        a, m, g = amp[:, :, None], mass[:, :, None], wid[:, :, None]
        bw_over_w = 4.0 * a * g / (4.0 * g * g * w2 + tf.square(g * g + m * m - w2))
        r = tf.reduce_sum(bw_over_w * tf.cast(active, dt)[:, :, None], axis=1)   # [B, Nnodes]

        rho = r[:, :self._n_main] * self._omega[None, :]
        if not self.rho_over_omega:
            rho = rho * self._omega[None, :]
        G = tf.matmul(r, self._kernel)                                  # [B, Nt//2+1] (tau = 0..Nt/2)

        # noise (mock generator, NoiseType "u"), symmetrised in tau
        J = self.n_jacks
        sig_half = self.noise_ampl * G * self._tau_plus1[None, :]
        z = self.rng.normal([B, J, self.Nt // 2 + 1], dtype=dt)
        jacks = tf.gather(G[:, None, :] + sig_half[:, None, :] * z, self._idx_full, axis=-1)  # [B, J, Nt]

        if J == 1:
            corr = jacks[:, 0, :]
            sigma = tf.gather(sig_half, self._idx_full, axis=-1)
        else:
            corr = tf.reduce_mean(jacks, axis=1)
            sq = tf.reduce_sum(tf.square(jacks - corr[:, None, :]), axis=1)
            sigma = tf.sqrt((J - 1.0) * sq / J)

        o = self.out_dtype
        return tf.cast(rho, o), tf.cast(corr, o), tf.cast(sigma, o)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def sample_batch(self, batch_size: int):
        """One fresh batch as (rho, G_noisy, sigma) tensors on the compute device."""
        return self._sample(int(batch_size))

    def batches(self, batch_size: int) -> Iterator:
        """Infinite iterator of fresh batches. Tensors stay on the GPU (zero host copies);
        use this directly in a custom training loop or as a Keras fit() generator."""
        while True:
            yield self._sample(int(batch_size))

    def generator(self, chunk: int = 1024):
        """Infinite generator of individual numpy (rho, G_noisy, sigma) samples."""
        for rho, corr, sig in self.batches(chunk):
            rho, corr, sig = rho.numpy(), corr.numpy(), sig.numpy()
            for i in range(chunk):
                yield rho[i], corr[i], sig[i]

    def as_tf_dataset(self, batch_size: int) -> tf.data.Dataset:
        """tf.data wrapper (kept for compatibility). tf.data runs python generators on the
        host, so each batch makes one small GPU->CPU copy; prefer `batches()` for the
        fastest path."""
        output_signature = (
            tf.TensorSpec(shape=(batch_size, len(self.omega)), dtype=self.out_dtype),  # rho (X)
            tf.TensorSpec(shape=(batch_size, len(self.tau)), dtype=self.out_dtype),          # G_noisy (y)
            tf.TensorSpec(shape=(batch_size, len(self.tau)), dtype=self.out_dtype),          # sigma (z)
        )
        ds = tf.data.Dataset.from_generator(
            lambda: self.batches(batch_size), output_signature=output_signature
        )
        return ds.prefetch(tf.data.AUTOTUNE)

    def sample_fixed_set(self, n_samples: int, seed: int = 0) -> List[Dict[str, np.ndarray]]:
        """Reproducible fixed-size set (validation / test). Uses its own seeded RNG."""
        local = OnTheFlySpectralDataGenerator(
            self.Nt, self.omega, self.volume, self.n_bw_max, self.noise_level,
            self.kernel_type, self.n_jacks, seed, self.tail_correction,
            self.n_tail_nodes, self.mass_tries, self.dtype, self.out_dtype,
            tau=self.tau, rho_over_omega=self.rho_over_omega
        )
        rho, corr, noise = (t.numpy() for t in local.sample_batch(n_samples))
        return [dict(fct=rho[i], corr=corr[i], noise=noise[i]) for i in range(n_samples)]


if __name__ == "__main__":
    import time

    print("devices:", [d.name for d in tf.config.list_physical_devices()])

    Nt = 64
    omega = np.linspace(0.0, 2.0, 500)
    gen = OnTheFlySpectralDataGenerator(Nt, omega, volume=VOL_O, n_bw_max=3,
                                        noise_level=3, kernel_type=0, seed=0)

    rho, G, sigma = gen.sample_batch(128)
    print(f"rho {rho.shape}, G {G.shape}, sigma {sigma.shape}")

    for bs in (128, 1024):
        it = gen.batches(bs)
        next(it)[0].numpy()  # warm-up / tracing
        n = 200
        t0 = time.perf_counter()
        for _ in range(n):
            out = next(it)
        out[0].numpy()  # sync
        dt = time.perf_counter() - t0
        print(f"batch {bs}: {dt / n * 1e3:.3f} ms/batch, {n * bs / dt:,.0f} samples/s")

    test_set = gen.sample_fixed_set(n_samples=1000, seed=42)
    print(f"fixed test set: {len(test_set)} samples, "
          f"fct {test_set[0]['fct'].shape}, corr {test_set[0]['corr'].shape}")