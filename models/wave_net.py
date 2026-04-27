"""
WaveNetwork: coupled damped oscillators with Hebbian learning.

Architecture
------------
N real-valued harmonic oscillators with state (x_i, v_i):
    ẍ_i + 2γω_i ẋ_i + ω_i² x_i = I_i(t) + Σ_j W_rec[i,j] · x_j(t)

where:
  ω_i  : natural frequency (log-spaced, rad/frame)
  γ    : damping ratio (uniform, Q = 1/(2γ))
  I_i  : input current = h_i · (W_in[i] · u[t])
  h_i  : homeostatic gain (adaptive)
  W_in : fixed random input coupling (N × n_mel)
  W_rec: learned Hebbian recurrent coupling (N × N)

Integration: symplectic Euler with K sub-steps per mel frame.
Input: log-mel frames (40-D, 10ms hop, same as all sequential baselines).
Readout: Ridge regression on [mean, last] oscillator x-states over
         non-silent frames — identical readout protocol to ESN.

Training protocol (brain-plausible)
------------------------------------
Phase A (Hebbian — unsupervised):
  For each epoch, run all training clips, collect non-silent states,
  update W_rec via batch covariance Hebbian rule:
      ΔW = η · (X - θ)ᵀ(X - θ) / n_speech
  Update homeostatic gain h and threshold θ after each epoch.
  Monitor val_acc via a fast Ridge probe — stop at best val.

Phase B (readout — supervised):
  Rerun training clips with frozen W_rec, fit Ridge readout.
  Evaluate on test.

No global gradient anywhere — only the readout is supervised.
"""

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler


class WaveNetwork:
    """
    Parameters
    ----------
    N          : oscillator count (default 200, gives ~44k total params)
    n_mel      : input mel bands (40)
    omega_lo/hi: natural frequency range in rad/frame (1 frame = 10ms)
    gamma      : damping ratio; Q-factor = 1/(2*gamma)
    sigma_in   : fixed input weight scale
    K          : Euler sub-steps per frame (5 ensures stability up to 3 rad/fr)
    eta_hebb   : Hebbian learning rate
    eta_hom    : homeostatic EMA rate (per epoch)
    target_act : target RMS activity for homeostatic gain
    w_decay    : Hebbian weight decay per epoch
    ridge_alpha: Ridge L2 for readout
    seed       : RNG seed for W_in and random_coupling ablation
    """

    def __init__(
        self,
        N=200, n_mel=40, seed=0,
        omega_lo=0.1, omega_hi=3.0,
        gamma=0.1,
        sigma_in=0.1,
        K=5,
        eta_hebb=0.005,
        eta_hom=0.1,
        target_act=0.1,
        w_decay=0.005,
        ridge_alpha=1.0,
        # Ablation flags
        hebbian=True,
        homeostasis=True,
        random_coupling=False,  # fixed random W_rec instead of learned
        tanh_units=False,       # replace oscillator with tanh (ESN-like dynamics)
    ):
        self.N = N
        self.K = K
        self.eta_hebb = eta_hebb
        self.eta_hom = eta_hom
        self.target_act = target_act
        self.w_decay = w_decay
        self.ridge_alpha = ridge_alpha
        self.hebbian = hebbian
        self.homeostasis = homeostasis
        self.random_coupling = random_coupling
        self.tanh_units = tanh_units

        rng = np.random.RandomState(seed)

        # Oscillator natural frequencies: log-spaced
        omega = np.logspace(
            np.log10(omega_lo), np.log10(omega_hi), N
        ).astype(np.float32)
        self.omega = torch.tensor(omega)
        self.gamma = float(gamma)

        # Fixed random input coupling, rows scaled by ω² so that
        # equilibrium amplitude x_ss ≈ σ_in · mel_rms · √n_mel (uniform across ω).
        # Without this, low-ω units integrate indefinitely and high-ω units vanish.
        W_in = (rng.randn(N, n_mel) * sigma_in).astype(np.float32)
        W_in *= omega[:, None] ** 2
        self.W_in = torch.tensor(W_in)

        # Recurrent coupling
        if random_coupling:
            # Fixed random sparse matrix (oscillator-ESN ablation)
            W_rc = rng.randn(N, N).astype(np.float32)
            mask = (rng.rand(N, N) < 0.1).astype(np.float32)
            W_rc *= mask
            sr = np.max(np.abs(np.linalg.eigvals(W_rc)))
            if sr > 0:
                W_rc *= (0.9 / sr)
            np.fill_diagonal(W_rc, 0.0)
            self.W_rec = torch.tensor(W_rc)
        else:
            self.W_rec = torch.zeros(N, N)

        # Homeostatic state
        self.h = torch.ones(N)
        self.theta = torch.zeros(N)

        # Readout (fit in fit_readout)
        self.scaler = None
        self.clf = None
        self.device = torch.device("cpu")

    # ── Device management ────────────────────────────────────────────────

    def to(self, device):
        self.device = device
        for attr in ("omega", "W_in", "W_rec", "h", "theta"):
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    def param_count(self):
        """Return (reservoir_params, readout_params) for reporting."""
        if self.hebbian and not self.random_coupling:
            res = int(self.N ** 2)   # W_rec is learned
        else:
            res = 0
        readout = self.N * 2 * 10 if self.clf is not None else self.N * 2 * 10
        return res, readout

    # ── Forward pass ─────────────────────────────────────────────────────

    def forward(self, Xm: torch.Tensor):
        """
        Run oscillators on a batch of mel spectrograms.

        Parameters
        ----------
        Xm : (B, T, n_mel) float32

        Returns
        -------
        states : (B, T, N) float32 — x-positions at each frame
        mask   : (B, T) bool     — True = non-silent frame
        """
        B, T, _ = Xm.shape
        device = Xm.device

        x = torch.zeros(B, self.N, device=device)
        v = torch.zeros(B, self.N, device=device)

        dt = 1.0 / self.K
        omega_sq = self.omega ** 2          # (N,)
        damp = 2.0 * self.gamma * self.omega  # (N,)
        mask = (Xm.sum(-1) > 0)              # (B, T)

        x_history = []

        with torch.no_grad():
            for t in range(T):
                u = Xm[:, t, :]                      # (B, n_mel)
                I = (u @ self.W_in.T) * self.h        # (B, N) — input + homeostatic gain
                coupling = x @ self.W_rec.T           # (B, N) — from frame-start x

                if self.tanh_units:
                    # Ablation: Elman-style tanh update (no physics)
                    x = torch.tanh(I + coupling)
                    v = torch.zeros_like(v)
                else:
                    # K symplectic Euler sub-steps (coupling fixed at frame start)
                    for _ in range(self.K):
                        force = -omega_sq * x - damp * v + I + coupling
                        v = v + dt * force
                        x = x + dt * v
                    x = x.clamp(-20.0, 20.0)  # safety; homeostasis normally prevents this

                x_history.append(x.clone())

        states = torch.stack(x_history, dim=1)  # (B, T, N)
        return states, mask

    # ── Hebbian update ───────────────────────────────────────────────────

    def hebbian_update(self, states: torch.Tensor, mask: torch.Tensor):
        """
        Batch Hebbian update over all non-silent frames of all training clips.

        Uses one-pass covariance: Cov(X) = E[xxᵀ] - E[x]E[x]ᵀ
        """
        if not self.hebbian or self.random_coupling:
            return

        x_sp = states[mask]   # (n_speech, N)
        n = len(x_sp)
        if n < 2:
            return

        # ── Homeostasis ──────────────────────────────────────────────────
        if self.homeostasis:
            rms = x_sp.pow(2).mean(0).sqrt().clamp(min=1e-8)  # (N,)
            # Multiplicative gain adjustment via EMA
            self.h.mul_((self.target_act / rms).pow(self.eta_hom))
            self.h.clamp_(0.01, 100.0)

            mean_act = x_sp.mean(0)  # (N,)
            self.theta.mul_(1 - self.eta_hom).add_(mean_act, alpha=self.eta_hom)

        # ── Hebbian weight update ────────────────────────────────────────
        # Centered covariance: (1/n) Σ (x - θ)(x - θ)ᵀ
        x_c = x_sp - self.theta                      # (n_speech, N)
        dW = (x_c.T @ x_c) / n                       # (N, N)

        self.W_rec.mul_(1 - self.w_decay).add_(dW, alpha=self.eta_hebb)
        self.W_rec.fill_diagonal_(0.0)               # no self-coupling

    # ── Feature extraction ───────────────────────────────────────────────

    def get_features(self, states: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
        """
        [mean(x²), last(x)] over non-silent frames per clip.
        Returns (B, N*2) numpy array.

        mean(x²) is used instead of mean(x) because high-frequency oscillators
        oscillate symmetrically around zero — their signed mean cancels to ~0 over
        many frames, carrying no amplitude information. x² gives the power (∝ A²/2)
        which is constant regardless of phase, and works correctly for all frequencies.
        last(x) preserves phase information for lower-frequency oscillators.
        """
        B, T, N = states.shape
        out = torch.zeros(B, N * 2, device=states.device)
        for b in range(B):
            sp = states[b, mask[b]]
            if len(sp) > 0:
                out[b, :N] = sp.pow(2).mean(0)  # mean power per oscillator
                out[b, N:] = sp[-1]              # last state (phase/amplitude at clip end)
        return out.cpu().numpy()

    # ── Readout ──────────────────────────────────────────────────────────

    def fit_readout(self, features: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler()
        self.clf = RidgeClassifier(alpha=self.ridge_alpha)
        self.clf.fit(self.scaler.fit_transform(features), y)

    def predict_readout(self, features: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(features))
