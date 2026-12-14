import os
print("Starting supervisedml.py", flush=True)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
print(tf.__version__, flush=True)
from tensorflow import keras
from tensorflow.keras.models import load_model
from dataclasses import dataclass, field
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend for matplotlib
import matplotlib.pyplot as plt

import numpy as np
import itertools
import json
import argparse
import hashlib
import time
import pprint

from typing import List, Tuple, Callable, Dict

from train_data_creation import OnTheFlySpectralDataGenerator, VOL_O
print("Finished imports", flush=True)

tf.get_logger().setLevel('ERROR')

def KL_kernel_Momentum(
        Momentum, 
        Omega
        ):
    Momentum = Momentum[:, np.newaxis]  # Reshape Momentum as column to allow broadcasting
    ker = Omega / (Omega**2 + Momentum**2)  # Element-wise division
    return ker / np.pi 

def KL_kernel_Position_Vacuum(
        Position, 
        Omega,
        Nt=None
        ):
    if Nt is None:
        Nt = len(Position)
    Position = Position[:, np.newaxis]  # Reshape Position as column to allow broadcasting
    ker = np.exp(-Omega * np.abs(Position)) + np.exp(-Omega*(Nt-Position))
    return ker

def KL_kernel_Position_FiniteT(
        Position, 
        Omega,
        T
        ):
    Nt = 1/T
    Position = Position[:, np.newaxis]  # Reshape Position as column to allow broadcasting
    with np.errstate(divide='ignore', invalid='ignore'):
        ker = (np.exp(-Omega*Position) + np.exp(-Omega*(Nt-Position))) / (-np.expm1(-Omega*Nt))
    ker[:, Omega==0] = 0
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

class SupervisedNN(
    tf.keras.Model
    ):
    def __init__(
            self, 
            num_output_nodes: int, 
            **kwargs
            ):
        super(SupervisedNN, self).__init__(**kwargs)
        self.num_output_nodes = num_output_nodes
        # Layer 1
        self.hidden_layer1 = tf.keras.layers.Dense(6700, activation = 'relu')
        # Layer 2
        self.hidden_layer2 = tf.keras.layers.Dense(12168, activation = 'relu')
        # Layer 3
        self.hidden_layer3 = tf.keras.layers.Dense(1024, activation = 'relu')
        # Output layer
        self.output_layer = tf.keras.layers.Dense(num_output_nodes, activation = 'softplus')

    def call(
            self, 
            inputs: tf.Tensor
            ) -> tf.Tensor:
        x = self.hidden_layer1(inputs)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        return self.output_layer(x)
    
    def get_config(
            self
            ):
        config = super(SupervisedNN, self).get_config()
        config.update({"num_output_nodes": self.num_output_nodes})
        return config
    
    @classmethod
    def from_config(
            cls, 
            config
            ):
        num_output_nodes = config.pop('num_output_nodes')
        return cls(num_output_nodes=num_output_nodes, **config)
    
class LossCalculator:
    def __init__(
            self, 
            model: tf.keras.Model=None,
            std=None,
            kernel: tf.Tensor=None,
            delomega: tf.Tensor =None,
            lambda_g_func: Callable[[int], float]=lambda x:0.0,
            lambda_s_func: Callable[[int], float]=lambda x:0.0,
            lambda_l2_func: Callable[[int], float]=lambda x:0.0
            ):
        self.model = model
        self.std = std
        if self.std is None:
            self.std = tf.constant(1.0, dtype=tf.float32)
        else:
            self.std = tf.cast(self.std, dtype=tf.float32)
        self.kernel = kernel
        self.delomega = delomega
        self.lambda_g = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.lambda_s = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.lambda_l2 = tf.Variable(0.0, trainable=False, dtype=tf.float32)

    def l2_regularization(
            self, 
            weights: List[tf.Tensor] = None
            ) -> tf.Tensor:
        if weights is None:
            weights = self.model.trainable_weights
        return tf.reduce_sum([tf.nn.l2_loss(w) for w in weights])
    
    def smoothness_loss(
            self, 
            rho: tf.Tensor = None
            ) -> tf.Tensor:
        diff = tf.square(rho[:, 1:] - rho[:, :-1])
        return tf.reduce_mean(tf.reduce_sum(diff, axis=1))
    
    def custom_loss(
            self, 
            y_pred: tf.Tensor, 
            weighting: tf.Tensor, 
            y_true: tf.Tensor = None
            ) -> tf.Tensor:
        weighting = tf.cast(tf.squeeze(weighting), dtype=tf.float32)
        y_true = tf.cast(tf.squeeze(y_true), dtype=tf.float32)
        y_pred = tf.cast(tf.squeeze(y_pred), dtype=tf.float32)
        #weighting /= weighting[0]      ### dont need normalization when using sigma as noise in data creation
        tf.debugging.assert_equal(tf.shape(y_pred), tf.shape(y_true))
        tf.debugging.assert_equal(tf.shape(y_true), tf.shape(weighting))
        chi_squared = tf.square((y_true - y_pred)/ weighting)
        return tf.reduce_mean(chi_squared)
    
    def rho_loss(
            self, 
            rho: tf.Tensor, 
            rho_true: tf.Tensor
            ) -> tf.Tensor:
        rho_true = tf.cast(tf.squeeze(rho_true), dtype=tf.float32)
        rho = tf.cast(tf.squeeze(rho), dtype=tf.float32)
        tf.debugging.assert_equal(tf.shape(rho), tf.shape(rho_true))
        return tf.reduce_mean(tf.square(rho - rho_true))

    def total_loss(
            self, 
            rho: tf.Tensor, 
            y_true: tf.Tensor,
            err: tf.Tensor, 
            y_pred: tf.Tensor = None,
            rho_true: tf.Tensor = None
            ) -> Tuple[tf.Tensor, List[tf.Tensor]]:
        """
        computation of all of the loss functions relevant for the supervised architecture. total loss is combined of loss on the correlator,
        loss on the spectral function, smoothness loss and l2 regularization.
        """
        return tf.reduce_sum(self.loss_components(rho, y_true, err, y_pred, rho_true))
    
    def loss_components(
            self,
            rho: tf.Tensor,
            y_true: tf.Tensor,
            err: tf.Tensor,
            y_pred: tf.Tensor = None,
            rho_true: tf.Tensor = None
            ) -> List[tf.Tensor]:
        if y_pred is None:
            y_pred = Di(self.kernel, rho, self.delomega)
        main_loss = self.custom_loss(y_pred, err, y_true)
        smooth_loss = self.smoothness_loss(rho)
        l2_loss = self.l2_regularization()
        rho_loss = self.rho_loss(rho, rho_true) if rho_true is not None else tf.constant(0.0)
        return tf.stack([rho_loss, self.lambda_g * main_loss, self.lambda_s * smooth_loss, self.lambda_l2 * l2_loss])

N_TRAIN_LOSS_COLUMNS = 5

class networkTrainer:
    debug_plot_saved = False

    def __init__(
            self, 
            model: tf.keras.Model, 
            optimizer: tf.keras.optimizers.Optimizer, 
            loss_calculator: LossCalculator
            ):
       self.model = model
       self.optimizer = optimizer
       self.loss_calculator = loss_calculator

    @tf.function()
    def train_step(
            self,
            corr: tf.Tensor, 
            err: tf.Tensor, 
            rho_true: tf.Tensor = None
            ) -> Tuple[tf.Tensor, List[tf.Tensor]]:
        with tf.GradientTape() as tape:
            rho_pred = self.model(corr)
            components = self.loss_calculator.loss_components(rho=rho_pred, y_true=corr, err=err, rho_true=rho_true)
            total_loss_value = tf.reduce_sum(components)
        # Compute gradients and update weights
        gradients = tape.gradient(total_loss_value, self.model.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_weights))    
        return total_loss_value, components

    def trainloop(
            self, 
            dat: tf.data.Dataset,
            verbose: bool = False,
            samples_per_epoch: int = 4 * 10**5,
            batch_size: int = 128,
            ):
        train_losses = []
        component_history = []
        steps_per_epoch = samples_per_epoch // batch_size

        batches = dat.take(steps_per_epoch) if hasattr(dat, "take") else itertools.islice(dat, steps_per_epoch)

        for step, (rho_true, corr, err) in enumerate(batches):
            total_loss_value, components = self.train_step(corr=corr, err=err, rho_true = rho_true)
            train_losses.append(total_loss_value)
            component_history.append(components)
            if verbose and step % 50 == 0:
                print(f'Batch {step}/{steps_per_epoch} Loss: {total_loss_value}', flush=True)
        c = tf.reduce_mean(tf.stack(component_history), axis=0).numpy()
        self.last_epoch_components = c
        if verbose:
            print(f'  epoch mean: total {c.sum():.4f} | rho-MSE {c[0]:.4f} | lambda_g*chi2 {c[1]:.4f} '
                  f'| lambda_s*smooth {c[2]:.2e} | lambda_l2*L2 {c[3]:.4f}', flush=True)
        return train_losses

    def train(
            self, 
            num_epochs: int, 
            train_dat: tf.data.Dataset,
            verbose: bool = False,
            samples_per_epoch: int = 4 * 10**5,
            batch_size: int = 128,
            start_epoch: int = 0
            ) -> List[tf.Tensor]:
        t_losses = []
        net_num_epochs = num_epochs - start_epoch

        if verbose:
            print(f'Training for {net_num_epochs} epochs', flush=True)
            start_time = time.time()
        for epoch in range(start_epoch, start_epoch + num_epochs):
            if verbose:
                print(f'\nStart of epoch %d' %(epoch,), flush=True)
            train_losses = self.trainloop(train_dat, verbose, samples_per_epoch, batch_size)
            t_losses.append(tf.reduce_sum(train_losses))

        return t_losses
    
#Interface and runner classes
    
@dataclass
class networkParameters:
    lambda_g: List = field(default_factory=list)
    lambda_s: List = field(default_factory=list)
    lambda_l2: List = field(default_factory=list)
    epochs: List = field(default_factory=list)
    learning_rate: List = field(default_factory=list)
    batch_size: int = 128
    errorWeighting: bool = False
    networkStructure: str = ""

    def __post_init__(
            self
            ):
        # Ensure all entries in lambda_g, lambda_s, lambda_l2 and learning_rate are floats
        if not all(isinstance(item, float) for item in self.lambda_g):
            raise ValueError("All entries in lambda_g must be floats.")
        if not all(isinstance(item, float) for item in self.lambda_s):
            raise ValueError("All entries in lambda_s must be floats.")
        if not all(isinstance(item, float) for item in self.lambda_l2):
            raise ValueError("All entries in lambda_l2 must be floats.")
        
        # Ensure all entries in epochs are integers
        if not all(isinstance(item, int) for item in self.epochs):
            raise ValueError("All entries in epochs must be integers.")

def plot_network_performance(
        model,
        kernel,
        del_omega: float,
        omega: np.ndarray,
        x: np.ndarray,
        test_set: List[Dict[str, np.ndarray]],
        extractedQuantity: str = "RhoOverOmega",
        file_prefix: str = "performance",
        percentiles: Tuple[float, ...] = (10, 50, 90, 99),
    ) -> List[str]:
    """
    Plots of the trained network on the held-out test set (written to the working directory).

    <file_prefix>_examples.png : for a few test spectra, chosen at the given percentiles of the
        per-sample rho-MSE:
          left   - true spectral function vs network prediction
          middle - the noisy input correlator (with errors), the correlator of the true spectrum and
                   the correlator reconstructed from the network prediction (same forward model as the loss)
          right  - pull (G[rho_pred] - G_input)/sigma per tau; for a perfect reconstruction this is
                   noise-like with |pull| ~ 1, dots show the same quantity for the true spectrum
    <file_prefix>_summary.png  : distribution of the per-sample rho-MSE and chi^2 per tau over the whole test set.
    Returns the list of written files.
    """
    fct = np.stack([s["fct"] for s in test_set]).astype(np.float32)
    corr = np.stack([s["corr"] for s in test_set]).astype(np.float32)
    noise = np.stack([s["noise"] for s in test_set]).astype(np.float32)
    sigma = np.where(noise > 0, noise, np.nan)

    rho_pred = np.asarray(model(corr))
    G_pred = Di(kernel, rho_pred, del_omega).numpy()
    G_true = Di(kernel, fct, del_omega).numpy()
    mse = np.mean(np.square(rho_pred - fct), axis=1)
    pull_pred = (G_pred - corr) / sigma
    pull_true = (G_true - corr) / sigma
    chi2 = pull_pred**2

    rho_label = r"$\rho(\omega)/\omega$" if extractedQuantity == "RhoOverOmega" else r"$\rho(\omega)$"
    C_TRUE, C_PRED, C_DATA = "#1f2937", "#e4572e", "#6b7280"
    rc = {"font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11, "legend.fontsize": 9.5,
          "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
          "grid.linewidth": 0.6, "legend.frameon": False}
    written = []

    with plt.rc_context(rc):
        # --------------------- figure 1: individual examples ---------------------
        order = np.argsort(mse)
        picks = [int(order[int(round(p/100.0 * (len(order)-1)))]) for p in percentiles]
        n = len(picks)
        w_hi = omega[0]
        for i in picks:
            visible = np.maximum(fct[i], rho_pred[i]) > 0.01 * fct[i].max()
            w_hi = max(w_hi, omega[np.nonzero(visible)[0][-1]] if visible.any() else omega[-1])
        w_hi = min(omega[-1], max(1.15 * w_hi, 0.1 * omega[-1]))
        fig = plt.figure(figsize =(16.5, 3.5*n), constrained_layout=True)
        gs = fig.add_gridpec(n, 3, width_ratios=[1.25,1.25,1.0])
        for row, (p,i) in enumerate(zip(percentiles, picks)):
            case = "median case" if p == 50 else f"{p:g}th percentile of rho-MSE"
            ax = fig.add_subplot(gs[row, 0])
            ax.fill_between(omega, fct[i], color = C_TRUE, alpha=0.1)
            ax.plot(omega, fct[i], color = C_TRUE, lw =1.9, label = "true")
            ax.plot(omega, rho_pred[i], color=C_PRED, lw=1.9, ls="--", label="network")
            ax.set_xlim(omega[0], w_hi); ax.set_ylim(bottom=0)
            ax.set_ylabel(rho_label)
            ax.set_title(f"{case}  (rho-MSE = {mse[i]:.3g})", loc="left")
            if row == n - 1: ax.set_xlabel(r"$\omega$")
            if row == 0: ax.legend(loc="upper right")

            ax = fig.add_subplot(gs[row, 1])
            ax.errorbar(x, corr[i], yerr=sigma[i], fmt="o", ms=3.5, color=C_DATA, ecolor=C_DATA,
                        elinewidth=1.0, capsize=2, label="noisy input G")
            ax.plot(x, G_true[i], color=C_TRUE, lw=1.9, label=r"$G[\rho_{true}]$")
            ax.plot(x, G_pred[i], color=C_PRED, lw=1.9, ls="--", label=r"$G[\rho_{network}]$")
            ax.set_yscale("log"); ax.set_ylabel(r"$G(\tau)$")
            ax.set_title("correlator", loc="left")
            if row == n - 1: ax.set_xlabel(r"$\tau$")
            if row == 0: ax.legend(loc="upper center")

            ax = fig.add_subplot(gs[row, 2])
            ax.axhspan(-1, 1, color=C_DATA, alpha=0.15, lw=0)
            ax.bar(x, pull_pred[i], width=0.8, color=C_PRED, alpha=0.85, label="network")
            ax.plot(x, pull_true[i], "o", ms=3.2, color=C_TRUE, label="true spectrum")
            lim = 3.5
            if np.isfinite(pull_pred[i]).any():
                lim = max(3.5, min(1.15 * np.nanmax(np.abs(pull_pred[i])), 20.0))
            ax.set_ylim(-lim, lim); ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel(r"$(G[\rho]-G)/\sigma$")
            ax.set_title(f"data consistency  (chi2/Nt = {np.nanmean(chi2[i]):.2f})", loc="left")
            if row == n - 1: ax.set_xlabel(r"$\tau$")
            if row == 0: ax.legend(loc="best", ncol=2)
        fig.suptitle("Network performance on held-out test spectra", fontsize=14, fontweight="bold")
        f1 = f"{file_prefix}_examples.png"
        fig.savefig(f1, dpi=160, bbox_inches="tight"); plt.close(fig); written.append(f1)

        # ---------------- figure 2: whole-test-set summary ----------------
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
        bins = np.logspace(np.log10(max(mse.min(), 1e-12)), np.log10(mse.max()), 40)
        a1.hist(mse, bins=bins, color=C_PRED, alpha=0.85)
        a1.axvline(np.median(mse), color=C_TRUE, lw=1.8, label=f"median {np.median(mse):.3g}")
        a1.axvline(mse.mean(), color=C_TRUE, lw=1.8, ls="--", label=f"mean {mse.mean():.3g}")
        a1.set_xscale("log"); a1.set_xlabel("per-sample rho-MSE"); a1.set_ylabel("number of test spectra")
        a1.set_title(f"error distribution  (N = {len(mse)})", loc="left"); a1.legend()

        a2.plot(x, np.nanmean(chi2, axis=0), "o-", color=C_PRED, ms=4, label="mean over samples")
        a2.plot(x, np.nanmedian(chi2, axis=0), "s-", color=C_TRUE, ms=4, label="median over samples")
        a2.axhline(1.0, color=C_DATA, ls="--", lw=1.4, label="ideal reconstruction (~1)")
        a2.set_yscale("log"); a2.set_xlabel(r"$\tau$"); a2.set_ylabel(r"$\chi^2(\tau)$")
        a2.set_title("data consistency of the network output", loc="left"); a2.legend()
        f2 = f"{file_prefix}_summary.png"
        fig.savefig(f2, dpi=160, bbox_inches="tight"); plt.close(fig); written.append(f2)
    return written



class supervisedFit:
    def __init__(
            self,networkParameters:networkParameters
            ):
        self.lambda_g=networkParameters.lambda_g
        self.lambda_s=networkParameters.lambda_s
        self.lambda_l2=networkParameters.lambda_l2
        self.epochs=networkParameters.epochs
        self.learning_rate=networkParameters.learning_rate
        self.batch_size=networkParameters.batch_size
        self.errorWeighting=networkParameters.errorWeighting
        self.networkStructure=networkParameters.networkStructure

    def initKernel(
            self,
            extractedQuantity: str,
            finiteT_kernel: bool,
            Nt: int,
            x: np.ndarray,
            omega: np.ndarray
            ):
        if extractedQuantity=="RhoOverOmega" and finiteT_kernel:
            kernel=KL_kernel_Omega(KL_kernel_Position_FiniteT,x,omega,args=(1/Nt,))
        elif extractedQuantity=="RhoOverOmega" and finiteT_kernel==False:
            kernel=KL_kernel_Omega(lambda xx, om: KL_kernel_Position_Vacuum(xx, om, Nt),x,omega)
        elif extractedQuantity=="Rho" and finiteT_kernel:
            kernel=KL_kernel_Position_FiniteT(x,omega,1/Nt)
        elif extractedQuantity=="Rho" and finiteT_kernel==False:
            kernel=KL_kernel_Position_Vacuum(x,omega,Nt)
        else:
            raise ValueError("Invalid choice spectral function target")
        return kernel

    def fit_known(
            self, 
            x: np.ndarray, 
            error: np.ndarray, 
            correlator: np.ndarray, 
            finiteT_kernel: bool,
            Nt: int, 
            omega: np.ndarray, 
            model_file: str,
            extractedQuantity: str = "RhoOverOmega", 
            ) -> Tuple[np.ndarray, np.ndarray]:
        kernel = self.initKernel(extractedQuantity, finiteT_kernel, Nt, x, omega)
        del_omega = omega[1] - omega[0]
        errorWeight = error if self.errorWeighting else np.ones(len(x))
        model = load_model(model_file, custom_objects = {'SupervisedNN': SupervisedNN, 'LossCalculator': LossCalculator})
        correlator = tf.reshape(correlator, (1,len(correlator)))

        lossCalc = LossCalculator(
            model=model,
            kernel=kernel,
            delomega=del_omega,
            std=errorWeight,
            lambda_g_func=lambda x: self.lambda_g[0],
            lambda_s_func=lambda x: self.lambda_s[0],
            lambda_l2_func=lambda x: self.lambda_l2[0]
        )

        lossCalc.lambda_g.assign(self.lambda_g[-1])
        lossCalc.lambda_s.assign(self.lambda_s[-1])
        lossCalc.lambda_l2.assign(self.lambda_l2[-1])

        spectralFunction = model(correlator)
        comps = lossCalc.loss_components(rho=spectralFunction, y_true = correlator, err = error).numpy()
        chi2 = float(lossCalc.custom_loss(Di(kernel, spectralFunction, del_omega), error, correlator))
        losses = np.array([comps.sum(), chi2, comps[2], comps[3]], dtype=np.float64)
        return np.squeeze(spectralFunction), losses

    def fitCorrelator(
            self, 
            x: np.ndarray, 
            error: np.ndarray, 
            correlator: np.ndarray, 
            finiteT_kernel: bool, 
            Nt: int, 
            omega: np.ndarray,
            data_noise: float = 1e-3,
            extractedQuantity: str = "RhoOverOmega", 
            verbose: bool = True,
            samples_per_epoch: int = 4 * 10**5,
            data_seed=None,
            return_eval: bool = False,
            force_reinit: bool = False,
            make_plots: bool = True
            ) -> Tuple[np.ndarray, np.ndarray]:

        def eval_on_test_set(model, loss_calc, test_set):
            fct = np.stack([s["fct"] for s in test_set]).astype(np.float32)
            corr = np.stack([s["corr"] for s in test_set]).astype(np.float32)
            noise = np.stack([s["noise"] for s in test_set]).astype(np.float32)

            rho_pred = model(corr)
            total_loss_value = loss_calc.total_loss(rho=rho_pred, y_true=corr, err=noise, rho_true=fct)
            return total_loss_value


        kernel = self.initKernel(extractedQuantity, finiteT_kernel, Nt, x, omega)
        del_omega = omega[1] - omega[0]
        errorWeight = error if self.errorWeighting else np.ones(len(x))
        
        if self.networkStructure == "SupervisedNN":
            model = SupervisedNN(num_output_nodes=len(omega))
        if self.networkStructure != "SupervisedNN":
            raise ValueError("Invalid choice of network")
        

        if len(self.learning_rate) == 1:
            lr = self.learning_rate[0]
        else:
            lr = tf.keras.optimizers.schedules.PolynomialDecay(self.learning_rate[0], self.learning_rate[2], self.learning_rate[1], power=0.5)
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        training_loss_history = []
        
        lossCalc = LossCalculator(
            model=model,
            kernel=kernel,
            delomega=del_omega,
            std=errorWeight,
            lambda_g_func=lambda x: self.lambda_g[0],
            lambda_s_func=lambda x: self.lambda_s[0],
            lambda_l2_func=lambda x: self.lambda_l2[0]
        )

        root_seed = np.random.SeedSequence(data_seed)
        train_seed, test_seed = root_seed.spawn(2)
        n_bw_max = 3
        gen = OnTheFlySpectralDataGenerator(Nt, omega, volume=VOL_O, n_bw_max=n_bw_max,
                                            noise_level=data_noise, kernel_type = int(finiteT_kernel),
                                            tau=x, rho_over_omega=(extractedQuantity=="RhoOverOmega"),
                                            seed=train_seed)
        train_dat = gen.batches(self.batch_size)

        test_set = gen.sample_fixed_set(n_samples = 1000, seed=test_seed)

        if verbose:
            print("Loaded the dataset", flush=True)

        trainer = networkTrainer(model, optimizer, lossCalc)

        # Build variables before restoring so model and optimizer state can be matched.
        model(tf.zeros((1, len(x)), dtype=tf.float32))
        if hasattr(optimizer, "build"):
            optimizer.build(model.trainable_variables)

        checkpoint_step = tf.Variable(0, dtype=tf.int64, trainable=False, name="step")
        ckpt = tf.train.Checkpoint(
            step=checkpoint_step,
            model=model,
            optimizer=optimizer,
        )
        checkpoint_signature = {
            "networkStructure": self.networkStructure,
            "Nt": Nt,
            "extractedQuantity": extractedQuantity,
            "finiteT_kernel": finiteT_kernel,
            "omega_shape": omega.shape,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "samples_per_epoch": samples_per_epoch,
            "data_seed": data_seed,
            "errorWeighting": self.errorWeighting,
            "data_noise": data_noise,
            "lambda_g": self.lambda_g,
            "lambda_s": self.lambda_s,
            "lambda_l2": self.lambda_l2,
            "epochs": self.epochs,
        }
        signature_json = json.dumps(checkpoint_signature, sort_keys=True, default=list).encode()
        run_hash = hashlib.sha256(signature_json + x.tobytes() + omega.tobytes()).hexdigest()[:12]
        checkpoint_name = "tf.ckpts_{}_Nt{}_lg{}_ls{}_l2{}_{}".format(
            self.networkStructure,
            Nt,
            self.lambda_g[0],
            self.lambda_s[0],
            self.lambda_l2[0],
            run_hash,
        )
        checkpoint_dir = os.path.join(os.getcwd(), checkpoint_name)
        manager = tf.train.CheckpointManager(ckpt, checkpoint_dir, max_to_keep=3)

        # Path to signature file stored alongside checkpoints to enable
        # automatic detection of incompatible configurations.
        sig_file = os.path.join(checkpoint_dir, "checkpoint_signature.json")
        restore_allowed = True
        if os.path.exists(sig_file):
            try:
                with open(sig_file, 'r') as f:
                    saved_sig = json.load(f)
                diffs = []
                current_sig = json.loads(json.dumps(checkpoint_signature, default=list))
                for k in ("epochs","data_noise","errorWeighting","data_seed","samples_per_epoch","batch_size","learning_rate","finiteT_kernel","networkStructure", "extractedQuantity","Nt", "lambda_g", "lambda_s", "lambda_l2", "omega_shape"):
                    if saved_sig.get(k) != checkpoint_signature.get(k):
                        diffs.append((k, saved_sig.get(k), checkpoint_signature.get(k)))
                if diffs:
                    restore_allowed = False
                    print(f"Checkpoint signature mismatch, skipping restore. Differences: {diffs}", flush=True)
            except Exception as e:
                print(f"Unable to read checkpoint signature: {e}; will attempt restore.", flush=True)

        if manager.latest_checkpoint and not force_reinit and restore_allowed:
            ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
            print("Restored from {}".format(manager.latest_checkpoint), flush=True)
        else:
            if manager.latest_checkpoint and (force_reinit or not restore_allowed):
                reason = "force_reinit=True" if force_reinit else "signature mismatch"
                print(f"Found checkpoint but {reason} — skipping restore.", flush=True)
            else:
                print("Initializing from scratch.", flush=True)

        completed_epochs = int(checkpoint_step.numpy())
        loss_history_file = os.path.join(checkpoint_dir, "loss_history.npy")
        training_loss_history = []
        if completed_epochs > 0:
            previous = np.full((completed_epochs, N_TRAIN_LOSS_COLUMNS), np.nan)
            try:
                saved = np.load(loss_history_file)
                n_rows = min(len(saved), completed_epochs)
                previous[:n_rows] = saved[:n_rows]
            except Exception as e:
                print(f"Warning: no stored loss history for the {completed_epochs} restored epochs ({e}); filled with NaN.", flush=True)
            training_loss_history = list(previous)
        scheduled_epochs = 0
        for lambda_g, lambda_s, lambda_l2, epochs in zip(self.lambda_g, self.lambda_s, self.lambda_l2, self.epochs):
            scheduled_epochs_end = scheduled_epochs + epochs
            if completed_epochs >= scheduled_epochs_end:
                scheduled_epochs = scheduled_epochs_end
                if verbose:
                    print("Skipping completed checkpoint block through epoch {}".format(scheduled_epochs_end), flush=True)
                continue

            epochs_to_train = epochs - max(0, completed_epochs - scheduled_epochs)
            lossCalc.lambda_g.assign(lambda_g)
            lossCalc.lambda_s.assign(lambda_s)
            lossCalc.lambda_l2.assign(lambda_l2)
            trainer.optimizer = optimizer
            t_loss_history_tmp = trainer.train(
                epochs_to_train, train_dat, verbose=verbose, samples_per_epoch=samples_per_epoch, batch_size=self.batch_size
                )
            training_loss_history.extend(t_loss_history_tmp)
            checkpoint_step.assign_add(epochs_to_train)
            save_path = manager.save()
            # Save the signature next to the checkpoints so future runs can
            # detect whether the saved checkpoints match the current config.
            try:
                os.makedirs(checkpoint_dir, exist_ok=True)
                with open(sig_file, 'w') as f:
                    def _conv(o):
                        if hasattr(o, 'tolist'):
                            return o.tolist()
                        if isinstance(o, tuple):
                            return list(o)
                        return o
                    json.dump({k: _conv(v) for k, v in checkpoint_signature.items()}, f, sort_keys=True)
            except Exception as e:
                print(f"Warning: failed to write checkpoint signature: {e}", flush=True)
            try:
                np.save(loss_history_file, np.array(training_loss_history))
            except Exception as e:
                print(f"Warning: failed to write loss history: {e}", flush=True)
            if verbose:
                print("Saved checkpoint for step {}: {}".format(int(checkpoint_step), save_path), flush=True)
            scheduled_epochs = scheduled_epochs_end

            if verbose:
                print("-" * 40, flush=True)
        
        test_loss = eval_on_test_set(model, lossCalc, test_set)
        if verbose:
            print(f"Test loss on fixed set: {test_loss.numpy()}", flush=True)
            
        #reshape the input data to respect batch_size preferences of the network
        correlator = tf.reshape(correlator, (1,len(correlator)))
        spectralFunction = model(correlator)
        modelname = '{}_Nt{}_nbw{}_lg{}_ls{}_l2{}.keras'.format(self.networkStructure, Nt, n_bw_max, self.lambda_g[0], self.lambda_s[0], self.lambda_l2[0])
        model.save(modelname) # save the model

        if make_plots:
            try:
                files = plot_network_performance(model, kernel, del_omega, omega, x, test_set, 
                                                 extractedQuantity=extractedQuantity, 
                                                 file_prefix= modelname[:-len('.keras')] + '_performance')
                if verbose:
                    print(f"Saved performance plots: " + ", ".join(files), flush=True)
            except Exception as e:
                print(f"Warning: failed to generate performance plots: {e}", flush=True)

        if return_eval:
            return np.squeeze(spectralFunction), training_loss_history, modelname, float(test_loss.numpy())
        return np.squeeze(spectralFunction), training_loss_history, modelname
    
class ParameterHandler:
    def __init__(
            self, 
            paramsDefaultDict: dict
            ):
        self.allowed_params = paramsDefaultDict.keys()
        self.params = paramsDefaultDict
        
    def load_from_json(
            self, 
            config_path: str
            ) -> None:
        if config_path:
            with open(config_path, 'r') as f:
                data = json.load(f)
            for name in self.allowed_params:
                if name in data:
                    self.params[name] = data[name]

    def override_with_args(
            self, 
            args: argparse.Namespace
            ) -> None:
        for name in self.allowed_params:
            val = getattr(args, name, None)
            if val is not None:
                self.params[name] = val

    def check_parameters(
            self
            ) -> None:
        for name in self.allowed_params:
            if name == "outputFile" and self.params[name] is None:
                continue
            if name not in self.params or self.params[name] is None:
                raise ValueError(f"Parameter '{name}' is not set.")

    def load_params(
            self, 
            config_path: str, 
            args: argparse.Namespace
            ) -> None:
        self.load_from_json(config_path)
        self.override_with_args(args)
        self.check_parameters()

    def get_params(
            self
            ) -> dict:
        return self.params
    
    def getNetworkParams(
            self
            ) -> networkParameters:
        return networkParameters(
            lambda_g=self.params["lambda_g"],
            lambda_s=self.params["lambda_s"],
            lambda_l2=self.params["lambda_l2"],
            epochs=self.params["epochs"],
            learning_rate=self.params["learning_rate"],
            batch_size=self.params["batch_size"],
            errorWeighting=self.params["errorWeighting"],
            networkStructure=self.params["networkStructure"]
        )
    
    def get_extractedQuantity(
            self
            ) -> str:
        return self.params["extractedQuantity"]
    
    def get_correlator_file(
            self
            ) -> str:
        return os.path.abspath(self.params["correlatorFile"])

    def get_verbose(
            self
            ) -> bool:
        return self.params["verbose"]
    
    def get_correlator_cols(
            self
            ) -> List[int]:
        correlator_cols = self.params["correlatorCols"]
        if isinstance(correlator_cols, list):
            return correlator_cols
        if isinstance(correlator_cols, int):
            return [correlator_cols]
        if isinstance(correlator_cols, str) and ':' in correlator_cols:
            start_str, end_str = correlator_cols.split(':')
            start = int(start_str) if start_str else None
            end = int(end_str) if end_str else None
            return list(range(start if start is not None else 0, end + 1 if end is not None else len(np.loadtxt(self.params["correlatorFile"], max_rows=1))))
        if isinstance(correlator_cols, str) and correlator_cols.isdigit():
            return [int(correlator_cols)]
        if not correlator_cols:
            return []
        raise ValueError("correlator_cols must be an integer index, list of indices, or a string with a range (e.g., '6:10', '6:', ':10', ':').")
    
class FitRunner:
    def __init__(
            self, 
            parameterHandler: ParameterHandler
            ):
        self.parameterHandler = parameterHandler
        self.net_params = self.parameterHandler.getNetworkParams()
        self.fitter = supervisedFit(self.net_params)
        self.x, self.mean, self.error, self.correlators = self.extractColumns(
            self.parameterHandler.get_correlator_file(),
            self.parameterHandler.get_params()["xCol"],
            self.parameterHandler.get_params()["meanCol"],
            self.parameterHandler.get_params()["errorCol"],
            self.parameterHandler.get_correlator_cols()
        )
        self.omega = np.linspace(
            self.parameterHandler.get_params()["omega_min"],
            self.parameterHandler.get_params()["omega_max"],
            self.parameterHandler.get_params()["omega_points"]
        )
        self.data_noise = self.parameterHandler.get_params()["data_noise"]
        self.finiteT_kernel = self.parameterHandler.get_params()["FiniteT_kernel"]
        self.verbose = self.parameterHandler.get_verbose()
        self.extractedQuantity = self.parameterHandler.get_extractedQuantity()
        self.Nt = self.parameterHandler.get_params()["Nt"] or len(self.x)
        self.outputDir = os.path.abspath(self.parameterHandler.get_params()["outputDir"])
        self.outputFile = self.parameterHandler.get_params()["outputFile"] or f"{self.extractedQuantity}_{os.path.basename(self.parameterHandler.get_correlator_file())}"

    def extractColumns(
            self, 
            file: str, 
            x_col: int, 
            mean_col: int, 
            error_col: int, 
            correlator_cols: List[int]
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        data = np.loadtxt(file)
        x = data[:, x_col]
        mean = data[:, mean_col]
        error = data[:, error_col]
        correlator = data[:, correlator_cols]
        return x, mean, error, correlator    

    def run_fit(
            self, 
            fittedQuantity, 
            messageString,
            results: List[np.ndarray], 
            training_loss_histories: List[np.ndarray]
            ) -> None:
        start_time = time.time()
        print("=" * 40, flush=True)
        print(messageString, flush=True)
        print("=" * 40, flush=True)
        sf, t_loss_history, modelname = self.fitter.fitCorrelator(
            self.x,
            self.error,
            fittedQuantity,
            self.finiteT_kernel,
            self.Nt,
            self.omega,
            self.data_noise,
            extractedQuantity=self.extractedQuantity,
            verbose=self.verbose
        )
        if self.verbose:
            print("-" * 40, flush=True)
            print(f"Training time: {time.time() - start_time:.2f} seconds", flush=True)
        results.append(sf)
        training_loss_histories.append(t_loss_history)
        return modelname

    def pred_res(
            self, 
            fittedQuantity, 
            messageString, 
            results: List[np.ndarray], 
            loss_histories: List[np.ndarray], 
            model_file: str
            ) -> None:
        print("=" * 40, flush=True)
        print(messageString, flush=True)
        print("=" * 40, flush=True)
        spectralFunction, losses = self.fitter.fit_known(
            self.x,
            self.error,
            fittedQuantity,
            self.finiteT_kernel,
            self.Nt,
            self.omega,
            model_file,
            extractedQuantity=self.extractedQuantity,
        )
        if self.verbose:
            print("-" * 40, flush=True)
        results.append(np.squeeze(spectralFunction))
        loss_histories.append(losses)
    
    def run_fits(
            self
            ) -> Tuple[np.ndarray, np.ndarray]:
        results = []
        training_loss_histories = []
        pred_loss_histories = []
        if self.correlators.ndim == 1:
            self.correlators = np.array([self.correlators])
        else:
            self.correlators = self.correlators.T
        n_correlators = self.correlators.shape[0]
        if self.parameterHandler.get_params()["eval_model"]:
            self.pred_res(self.mean, "Fitting mean correlator", results, pred_loss_histories, self.parameterHandler.get_params()["model_file"])
            for i, corr in enumerate(self.correlators):
                self.pred_res(corr, f"Fitting correlator sample {i+1}/{n_correlators}", results, pred_loss_histories, self.parameterHandler.get_params()["model_file"])
        else:
            model_name = self.run_fit(self.mean, "Fitting mean correlator", results, training_loss_histories)
            for i, corr in enumerate(self.correlators):
                self.pred_res(corr, f"Fitting correlator sample {i + 1}/{n_correlators}", results, pred_loss_histories, model_name)
        train_hist = np.asarray(training_loss_histories[0], dtype=float) if len(training_loss_histories) else np.empty((0, N_TRAIN_LOSS_COLUMNS))
        pred_hist = np.asarray(pred_loss_histories, dtype=float).reshape(len(pred_loss_histories), -1)
        return np.array(results), train_hist, pred_hist

    def calculate_mean_error(
            self, 
            mean: np.ndarray, 
            samples: np.ndarray, 
            errormethod: str = "jackknife"
            ) -> np.ndarray:
        N = len(samples)
        fac = N - 1 if errormethod == "jackknife" else 1
        if errormethod not in ["jackknife", "bootstrap"]:
            raise ValueError("Invalid choice of error estimation method")
        return np.sqrt(fac / N * np.sum((samples - mean) ** 2, axis=0))

    def save_results(
            self,
            mean: np.ndarray, 
            error: np.ndarray, 
            samples: np.ndarray, 
            training_loss_history: np.ndarray, 
            pred_loss_history: np.ndarray
            ) -> None:
        header = "Omega " + self.extractedQuantity + "_mean"
        if samples is not None and error is not None:
            header += f" {self.extractedQuantity}_error"
            for i in range(len(samples)):
                header += f" {self.extractedQuantity}_sample_{i}"
            writeData = np.column_stack((self.omega, mean, error, samples.T))
        else:
            writeData = np.column_stack((self.omega, mean))
        os.makedirs(self.outputDir, exist_ok=True)
        np.savetxt(os.path.join(self.outputDir, self.outputFile), writeData, header=header)
        if self.parameterHandler.get_params()["saveParams"]:
            self.save_params(self.parameterHandler.get_params(), os.path.join(self.outputDir, self.outputFile + ".params"))
        if self.parameterHandler.get_params()["saveLossHistory"]:
            self.save_training_loss_history(training_loss_history, os.path.join(self.outputDir, self.outputFile + ".trainloss.dat"))
            self.save_pred_loss_history(pred_loss_history, os.path.join(self.outputDir, self.outputFile + ".predloss.dat"))

    def save_training_loss_history(
            self, 
            history: np.ndarray, 
            outputFile: str
            ) -> None:
        history = np.asarray(history, dtype=float).reshape(-1, N_TRAIN_LOSS_COLUMNS)
        if len(history) == 0:
            return   # nothing was trained (eval_model)
        data = np.column_stack((np.arange(1, len(history) + 1), history))
        header = "epoch total_loss rho_mse lambda_g_chi2 lambda_s_smooth lambda_l2_L2   (epoch means; weighted terms, total = sum of the four)"
        np.savetxt(outputFile, data, header=header, fmt=["%d"] + ["%.8e"] * N_TRAIN_LOSS_COLUMNS)

    def save_pred_loss_history(
            self,
            history: np.ndarray,
            outputFile: str
            ) -> None:
        history = np.asarray(history, dtype=float).reshape(len(history), -1)
        if len(history) == 0:
            return
        has_mean = bool(self.parameterHandler.get_params()["eval_model"])   # in eval mode the mean correlator is fitted first
        labels = (["mean"] if has_mean else []) + [f"sample_{i}" for i in range(len(history) - int(has_mean))]
        with open(outputFile, "w") as f:
            f.write("# fit total_loss chi2 lambda_s_smooth lambda_l2_L2   (total = lambda_g*chi2 + the last two; chi2 is unweighted, w.r.t. the data error)\n")
            for label, row in zip(labels, history):
                f.write(label + " " + " ".join(f"{v:.8e}" for v in row) + "\n")


    def save_params(
            self, 
            params: dict, 
            outputFile: str
            ) -> None:
        with open(outputFile + '.json', 'w') as f:
            json.dump(params, f, indent=4)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def initializeArgumentParser(
        paramsDefaultDict: dict
        ) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="supervisedml",
        description="Train and fit spectral functions to provided correlators using a supervised neural network."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        default="",
        help="Path to JSON configuration file"
    )
    
    for name, default in paramsDefaultDict.items():
        typeArg=type(default)
        if typeArg==bool:
            typeArg=str2bool
        typeString=typeArg.__name__
        if typeArg==list:
            nargsArg='+'
            typeArg=type(default[0])
            typeString=f"List of {typeArg.__name__}"
        else:
            nargsArg=None
        parser.add_argument(
            f"--{name}",
            type=typeArg,
            nargs=nargsArg,
            # default=default,
            help=f"Value for parameter '{name}'"
        )
    return parser

def main(
        paramsDefaultDict
        ):
    parser=initializeArgumentParser(paramsDefaultDict)
    args = parser.parse_args()
    parameterHandler = ParameterHandler(paramsDefaultDict)
    parameterHandler.load_params(args.config,args)

    if parameterHandler.get_verbose():
        print("*"*40, flush=True)
        print("Running fits with the following parameters:", flush=True)
        pprint.pprint(parameterHandler.get_params())

    fitRunner = FitRunner(parameterHandler)
    print("Created FitRunner", flush=True)
    results, training_loss_histories, pred_loss_histories = fitRunner.run_fits()
    mean = results[0]
    if len(results)>1:
        samples = results[1:]
        error = fitRunner.calculate_mean_error(mean,samples,parameterHandler.get_params()["errormethod"])
    else:
        samples = None
        error = None
    fitRunner.save_results(mean,error,samples,training_loss_histories, pred_loss_histories)



paramsDefaultDict = {
    #choice of SupervisedNN, UnsupervisedNN, Gaussian, MEM
    "networkStructure": "SupervisedNN",
    #NetworkParams (Ai specrec)
    "lambda_g": [1e-2],
    "lambda_s": [1e-5],
    "lambda_l2": [1e-8],
    "epochs": [100],
    "learning_rate": [1e-4],
    "errorWeighting": True,
    #Supervised specific
    "batch_size": 128,
    "eval_model": False,
    "model_file": "",
    "data_noise": 1e-3,
    #Correlator/Rho params
    "omega_min": 0,
    "omega_max": 10,
    "omega_points": 500,
    "Nt": 0,
    "extractedQuantity": "RhoOverOmega",
    "FiniteT_kernel": True,
    "correlatorFile": "",
    "xCol": 0,
    "meanCol": 1,
    "errorCol": 2,
    "correlatorCols": "3:",
    "errormethod": "jackknife",
    #General Params
    "saveParams": False,
    "saveLossHistory": False,
    "verbose": False,
    "outputFile": "",
    "outputDir": ""

}



if __name__ == "__main__":
    main(paramsDefaultDict)
