# Method — LPM-aware JEPA pretraining (Stage 5)

**Status:** contingent on H1 (Week-1). If `corr(LPM, mIoU) >= 0.6`, this is the
Wk-3–4 method. The diagnostic (LPM) and the method (below) form one story:
*we identify the quantity that predicts dense quality, then optimize it directly.*

---

## 1. Setup and notation

Image `x`, patchified into a grid of `N = H·W` patches. I-JEPA uses an online
encoder `f_θ`, an EMA target encoder `f_ξ` (`ξ ← m·ξ + (1−m)·θ`), and a predictor
`p_φ`. For a context block `C` and target block `T`:

- target tokens (no grad): `s_t = f_ξ(x)_t`, `t ∈ T`
- predicted tokens: `ŝ_t = p_φ(f_θ(x)_C, e_t)`, where `e_t` is the positional query

Baseline I-JEPA objective:

    L_jepa(θ, φ) = (1/|T|) Σ_{t∈T} || ŝ_t − sg(s_t) ||_1            (1)

with `sg` the stop-gradient. Collapse is avoided by the encoder asymmetry
(EMA + stop-grad), **not** by a contrastive term.

Let `N(t)` be the local spatial neighborhood of patch `t` (the same operator as
`src/lpm.py:local_pool`), and `ḡ = (1/N) Σ_j f_ξ(x)_j` the global gist token.

---

## 2. The gap, stated formally

Week-1 estimates the **Local Prediction Margin**

    LPM(f) = I(z_t ; z_{N(t)}) − I(z_t ; ḡ).                        (2)

Three recent methods raise dense quality by, in effect, increasing the **first**
term of (2) through different heuristics:

| method | mechanism | effect on (2) |
|---|---|---|
| DMT-JEPA | discriminative neighbor targets | ↑ `I(z_t; z_{N(t)})` |
| Dense-JEPA | semantic-neighbor aggregated targets | ↑ `I(z_t; z_{N(t)})` |
| V-JEPA 2.1 | distance-weighted context-token loss | ↑ local supervision near masks |

None *derive* their term from a measured quantity, and none control the **margin**
(they may also raise the global term, diluting the gain). Our method optimizes the
margin directly and is, to our knowledge, the first to do so.

---

## 3. Objective

Add a **local-margin regularizer** to (1). Introduce a lightweight local predictor
`q_ψ` (a 2-layer MLP, ~1% of encoder params) that must reconstruct a target token
from its *local neighbors only*:

    L_local(θ, ψ) = (1/|T|) Σ_{t∈T} || q_ψ( pool(f_θ(x)_{N(t)}) ) − sg(s_t) ||_1   (3)

and an **anti-shortcut** term that *penalizes* predictability from the gist, so we
optimize the margin rather than raw local predictability:

    L_global(θ) = (1/|T|) Σ_{t∈T} || r(sg(ḡ)) − sg(s_t) ||_1                        (4)

where `r` is a *frozen, randomly-initialized* linear map (a fixed global-readout
probe; not trained, so it cannot collapse the representation — it only measures how
much the gist alone explains `s_t`). The full objective:

    L = L_jepa  +  α · L_local  −  β · min(L_global, κ)              (5)

- `α > 0` pulls local neighbors to be *sufficient* for a patch (raises term 1 of (2)).
- `−β` rewards the representation for **not** being gist-predictable (lowers term 2);
  the `min(·, κ)` clamp prevents the negative term from dominating / diverging.
- Recover I-JEPA exactly at `α = β = 0` — clean ablation axis.

### 3.1 Margin-aware target sampling (optional, second contribution)
Instead of uniform target blocks, sample target patches with probability

    P(t) ∝ exp( m̂_t / τ ),   m̂_t = ŝ-margin estimate of patch t              (6)

where `m̂_t` is the per-patch local-minus-global residual reduction, computed
*for free* from the current forward pass (reuse `f_θ(x)`). This focuses capacity on
high-margin regions — the patches LPM says matter for dense transfer. `τ→∞`
recovers uniform sampling (ablation axis).

---

## 4. Gradient sketch

Only (3) and (4) are new. For (3), with `u_t = pool(f_θ(x)_{N(t)})`:

    ∂L_local/∂ψ = (1/|T|) Σ_t sign(q_ψ(u_t) − s_t) · ∂q_ψ(u_t)/∂ψ
    ∂L_local/∂θ = (1/|T|) Σ_t Jᵀ_{q,u} sign(q_ψ(u_t) − s_t) · ∂u_t/∂θ

`pool` is a fixed linear (depthwise box-mean) operator, so `∂u_t/∂θ` is just the
encoder Jacobian averaged over `N(t)` — no new backward machinery. (4) contributes
`−β · sign(r(ḡ) − s_t) · ∂ḡ/∂θ` only while `L_global < κ` (else the clamp zeroes
its gradient). Targets carry `sg`, so no gradient flows through `f_ξ`; collapse
guarantees of I-JEPA are preserved.

---

## 5. Algorithm

```
for x in loader:
    z   = f_θ(x)                      # online features [N, d]
    s   = stopgrad(f_ξ(x))           # EMA target features [N, d]
    g   = stopgrad(s.mean(0))        # gist
    m   = local_margin(z)            # per-patch margin estimate (eq. 6), no grad
    C, T = sample_blocks(m, tau)     # margin-aware (or uniform if tau=inf)

    L1  = jepa_loss(p_φ(z[C], T), s[T])                 # eq. 1
    u   = pool(z, N(T))                                 # local neighbor pools
    L2  = l1(q_ψ(u), s[T])                              # eq. 3
    L3  = l1(r(g), s[T]).clamp(max=kappa)              # eq. 4 (r frozen)
    loss = L1 + alpha*L2 - beta*L3                      # eq. 5
    loss.backward();  opt.step()
    ema_update(ξ, θ, m_ema)
```

## 6. Complexity

Overhead vs. I-JEPA per step:
- `pool`: one depthwise box-conv over the grid — `O(N·d·k²)`, `k=3` → negligible.
- `q_ψ`, `r`: applied to `|T|` tokens — `O(|T|·d·h)`, `h=512` → ≈1–2% FLOPs.
- margin estimate: reuses `z`, one extra ridge-free closed-form pass on a
  subsample — `O(d²)` amortized.

Net: < 5% wall-clock over I-JEPA; **no extra forward passes**, no extra encoders.

## 7. Experiments this method demands (Stage 7 preview)
- Main: ADE20K / Cityscapes / COCO frozen-feature linear-decoder vs I-JEPA,
  DMT-JEPA, Dense-JEPA at **matched compute** (ViT-S/B, same data/epochs).
- Ablations: `α`, `β`, `κ`, `τ`, window size; (5) at `α=β=0` must reproduce I-JEPA.
- Mechanism: show training raises measured LPM (eq. 2) and that LPM gain
  tracks mIoU gain — closes the loop between diagnostic and method.
- Cost: report the <5% overhead claim empirically.

## 8. Risks specific to the method
- `−β L_global` can destabilize; the `κ` clamp + warmup on `β` is the mitigation.
- If margin-aware sampling helps little, drop §3.1 and ship the regularizer alone
  (cleaner, still novel).
- "Unifies prior heuristics" is a strong claim — support it by showing DMT/Dense-JEPA
  are special cases of (5) under specific `(α, β, q_ψ)` choices in the appendix.
