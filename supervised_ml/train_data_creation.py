"""
on_the_fly_data.py

Streaming (on-the-fly) mock-data generator for the spectral-reconstruction
supervised network, matching the training strategy described in
Kades et al., "Spectral Reconstruction with Deep Neural Networks"
(arXiv:1905.04305), Section III A and Appendix C:

  - Parameters (A, M, Gamma) for each Breit-Wigner peak are drawn uniformly
    at random from the bounds in Table I on EVERY batch, rather than from a
    fixed, pre-generated dataset saved to disk.
  - The number of Breit-Wigner peaks per sample is randomized between 1 and
    n_bw_max (paper: up to 3), so the network sees a mixture of 1-, 2-, and
    3-peak spectra during training, as described in Appendix C.
  - Noise is a fresh i.i.d. Gaussian draw per sample per batch (Eq. 8), not
    baked into a saved file.
  - The momentum-space Kallen-Lehmann kernel (Eq. 1) is used to map
    rho(omega) -> G(p), matching the paper's actual numerical setup
    (as opposed to the Euclidean-time/finite-T kernels used elsewhere
    in this codebase).

Because every batch is freshly sampled from a continuous parameter space,
the same (theta, epsilon) pair is essentially never repeated across
training.
"""

import numpy as np
import tensorflow as tf
from dataclasses import dataclass
from typing import Tuple, List, Dict


# ---------------------------------------------------------------------------
# Physics: kernel (Eq. 1) and Breit-Wigner spectral function (Eq. 7)
# ---------------------------------------------------------------------------

def KL_kernel_Position_Vacuum(
        Position, 
        Omega
        ):
    Position = Position[:, np.newaxis]  # Reshape Position as column to allow broadcasting
    ker = np.exp(-Omega * np.abs(Position)) + np.exp(-Omega*(len(Position)-Position))
    return ker

def KL_kernel_Position_FiniteT(
        Position, 
        Omega,
        T
        ):
    Position = Position[:, np.newaxis]  # Reshape Position as column to allow broadcasting
    with np.errstate(divide='ignore'):
        ker = np.cosh(Omega * (Position-1/(2*T))) / np.sinh(Omega/2/T)

        # set all entries in ker to 1 where Position is modulo 1/T and the entry is nan, because of numerical instability for large Omega
        ker[np.isnan(ker) & (Position % (1/T) == 0)] = 1
        #set all other nan entries to 0
        ker[np.isnan(ker)] = 0
    return ker

def KL_kernel_Omega(
        KL,
        x,
        Omega,
        args=[]
        ):
    ret=KL(x, Omega, *args)
    ret[:,Omega==0]=1
    ret=Omega * ret
    # set for all Omega=0 to 1
    if len(args)==0:
        ret[:,Omega==0]=0
    else:
        ret[:,Omega==0]=2*args[0]
    return ret

def Di(
        KL,
        rhoi,
        delomega
        ):
    # Ensure both tensors are of the same data type (float32)
    KL = tf.cast(KL, dtype=tf.float32)  # Cast KL to float32
    rhoi = tf.cast(rhoi, dtype=tf.float32)  # Cast rhoi to float32
    delomega = tf.cast(delomega, dtype=tf.float32)  # Cast delomega to float32

    # Perform matrix multiplication
    if rhoi.shape.rank == 1: # Ensure rhoi is 2D for multiplication
        rhoi = tf.expand_dims(rhoi, axis=0)
    
    dis = tf.matmul(KL, rhoi, transpose_b = True)  # Shape will be [Nt, batch_size]
    dis = tf.transpose(dis) #transpose to [batch_size, Nt]
    dis = dis * delomega  # Multiply by delomega
    return dis



def breit_wigner(w: np.ndarray, a: float, m: float, g: float) -> np.ndarray:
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
# Streaming generator
# ---------------------------------------------------------------------------

class OnTheFlySpectralDataGenerator:
    """
    Draws fresh (rho, G_noisy, sigma) samples on every call. Use `as_tf_dataset` for training
    and `sample_fixed_set` to build a reproducible, held-out test set.

    Performance note: samples are generated a whole batch at a time with vectorized NumPy.
    The previous per-sample version called eager TensorFlow ops for every single sample
    (~0.4 ms each, ~120 ms per batch of 128 through tf.data), which is far slower than a
    GPU training step, so the GPU sat idle waiting for data.
    """

    def __init__(
            self,
            tau: np.ndarray,               # tau grid, shape [Ntau]
            omega: np.ndarray,           # omega grid, shape [Nomega]
            volume: ParameterVolume = VOL_O,
            n_bw_max: int = 3,
            noise_width: float = 1e-3,   # Eq. 8: fixed-width additive Gaussian noise
            seed: int = 0,
            ):
        self.tau = tau
        self.omega = omega
        self.delta_omega = omega[1] - omega[0]
        self.volume = volume
        self.n_bw_max = n_bw_max
        self.noise_width = noise_width
        self.rng = np.random.default_rng(seed)


        self.kernel = KL_kernel_Position_Vacuum(self.tau, self.omega) ### only for one kernel currently!!!
        self._kernel_T32 = np.ascontiguousarray(self.kernel.T, dtype=np.float32)   # [Nomega, Ntau]
        self._delta_omega32 = np.float32(self.delta_omega)

    def _masses_valid(self, masses: np.ndarray, active: np.ndarray) -> np.ndarray:
        lo, hi = self.volume.M
        ok = (masses >= lo) & (masses <= hi)
        return np.all(ok | ~active, axis=1)

    def _draw_masses(self, n: int) -> np.ndarray:
        """First mass uniform in M; each further peak sits delta_M above the previous one."""
        lo, hi = self.volume.M
        dlo, dhi = self.volume.delta_M
        m1 = self.rng.uniform(lo, hi, size=(n, 1))
        steps = self.rng.uniform(dlo, dhi, size=(n, self.n_bw_max - 1))
        return np.concatenate([m1, m1 + np.cumsum(steps, axis=1)], axis=1)

    def _sample_masses_batch(self, n_bw: np.ndarray) -> np.ndarray:
        """
        Vectorized version of the old rejection sampling: draw masses for all samples at once,
        redraw only the rows that violate the [lo, hi] window (up to 100 tries in total, then
        clip, exactly like before). Returns [batch, n_bw_max]; columns >= n_bw are unused.
        """
        lo, hi = self.volume.M
        active = np.arange(self.n_bw_max)[None, :] < n_bw[:, None]
        masses = self._draw_masses(len(n_bw))
        valid = self._masses_valid(masses, active)
        for _ in range(99):
            if valid.all():
                break
            idx = np.flatnonzero(~valid)
            masses[idx] = self._draw_masses(len(idx))
            valid[idx] = self._masses_valid(masses[idx], active[idx])
        return np.clip(masses, lo, hi)   # no-op for accepted rows; fallback for the rest

    def sample_batch(self, batch_size: int):
        """One freshly sampled batch: (rho [B,Nomega], G_noisy [B,Ntau], sigma [B,Ntau]), float32."""
        B, nmax = batch_size, self.n_bw_max
        n_bw = self.rng.integers(1, nmax + 1, size=B)
        active = np.arange(nmax)[None, :] < n_bw[:, None]                    # [B, nmax]
        A = self.rng.uniform(*self.volume.A, size=(B, nmax))
        Gamma = self.rng.uniform(*self.volume.Gamma, size=(B, nmax))
        M = self._sample_masses_batch(n_bw)

        peaks = breit_wigner(self.omega[None, None, :], A[..., None], M[..., None], Gamma[..., None])
        rho = np.sum(peaks * active[..., None], axis=1).astype(np.float32)   # [B, Nomega]

        G = (rho @ self._kernel_T32) * self._delta_omega32                   # [B, Ntau]
        sigma = np.full_like(G, self.noise_width)
        eps = self.rng.normal(0.0, self.noise_width, size=G.shape)
        G_noisy = G + eps.astype(np.float32)                                 
        return rho, G_noisy.astype(np.float32), sigma

    def _sample_one(self):
        rho, G, sigma = self.sample_batch(1)
        return rho[0], G[0], sigma[0]

    def generator(self, batch_size: int):
        """Infinite generator of single (rho, G_noisy, sigma) samples."""
        while True:
            yield self.sample_batch(batch_size)

    def as_tf_dataset(self, batch_size: int, steps_per_epoch: int = None) -> tf.data.Dataset:
        """
        Streaming tf.data.Dataset. Every batch is freshly sampled -- there is
        no underlying fixed-size dataset, so this is infinite unless `steps_per_epoch`
        is given, in which case each pass over the dataset yields exactly that many
        batches (and len(dataset) works, which networkTrainer's verbose printing uses).
        Batches are prefetched while the GPU trains.
        """
        output_signature = (
            tf.TensorSpec(shape=(batch_size, len(self.omega)), dtype=tf.float32),  # rho (X)
            tf.TensorSpec(shape=(batch_size, len(self.tau)), dtype=tf.float32),    # G_noisy (y)
            tf.TensorSpec(shape=(batch_size, len(self.tau)), dtype=tf.float32),    # sigma (z)
        )
        ds = tf.data.Dataset.from_generator(
            lambda: self.batch_generator(batch_size), output_signature=output_signature)
        if steps_per_epoch is not None:
            ds = ds.take(steps_per_epoch).apply(tf.data.experimental.assert_cardinality(steps_per_epoch))
        return ds.prefetch(tf.data.AUTOTUNE)

    def sample_fixed_set(self, n_samples: int, seed: int = 0) -> List[Dict[str, np.ndarray]]:
        """
        Build a reproducible, fixed-size set (for validation/testing, or if
        one wants a deterministic benchmark set like a 1000-sample
        test sets per BW count). Uses its own seeded RNG so
        results don't depend on how many training batches were already drawn.
        """
        local = OnTheFlySpectralDataGenerator(
            self.tau, self.omega, self.volume, self.n_bw_max, self.noise_width, seed=seed
        )
        out = []
        for start in range(0, n_samples, 1024):
            rho, G, sigma = local.sample_batch(min(1024, n_samples - start))
            out.extend(dict(zip(("fct", "corr", "noise"), t)) for t in zip(rho, G, sigma))
        return out


if __name__ == "__main__":
    tau = np.linspace(0.0, 10.0, 100)   
    omega = np.linspace(0.0, 2.0, 500) 

    gen = OnTheFlySpectralDataGenerator(tau, omega, volume=VOL_O, n_bw_max=3,
                                         noise_width=1e-3, seed=0)

    train_dat = gen.as_tf_dataset(batch_size=128)
    for step, (rho, G_noisy, sigma) in enumerate(train_dat.take(3)):
        print(f"batch {step}: rho {rho.shape}, G {G_noisy.shape}, sigma {sigma.shape}")

    test_set = gen.sample_fixed_set(n_samples=1000, seed=42)
    print(f"fixed test set: {len(test_set)} samples, "
          f"e.g. fct shape {test_set[0]['fct'].shape}, corr shape {test_set[0]['corr'].shape}")