# A unified local model for JANUS

[中文](projected-model.zh-CN.md) · [Theorems and counterexamples](theory.md) · [Validation](../benchmarks/feedback.md) · [Usage](residuals.md)

The same coefficients describe a parameter displacement and the residual change predicted by the observations. A small window can support a step in the sampled subspace. As the observations span the parameter space, the same model identifies a full Jacobian.

Version 0.3.7 reuses the projected model from [0.3.5](../benchmarks/projection.md) for continuous single-objective search with signed residuals. It uses measured improvements to decide when to refine a proposal.

## 1. Local coordinates

Stack $`n`$ observations as rows of the normalized parameter matrix $`X`$ and signed residual matrix $`R`$, with $`d`$ and $`m`$ columns respectively. Weight each observation by the reciprocal residual norm. Each term in the sum for the reference residual then has the same length. This reduces the influence of a single small reading compared with the previous inverse-squared weights. Skip the proposal if the window contains a zero residual.

```math
\begin{gathered}
a_i=\frac{\|r_i\|^{-1}}{\sum_j\|r_j\|^{-1}}, \\[4pt]
x_c=X^\top a,\quad r_c=R^\top a, \\[4pt]
D=X-\mathbf1 x_c^\top,\quad Y=R-\mathbf1 r_c^\top.
\end{gathered}
```

Take a compact SVD of $`D`$ and retain $`k`$ resolved directions. Each coefficient vector $`z`$ describes both a displacement $`Bz`$ and a predicted change $`Az`$, where $`B`$ and $`A`$ have $`d`$ and $`m`$ rows and $`k`$ columns each.

```math
D=U\Sigma V^\top,\qquad B=D^\top U=V\Sigma,\qquad A=Y^\top U.
```

```math
\begin{gathered}
\boxed{z_*=-A^+r_c,\qquad x_{\mathrm{trial}}=x_c+Bz_*} \\[4pt]
z_*=\underset{z\in\arg\min_t\|r_c+At\|_2^2}{\arg\min}\ \|z\|_2^2 .
\end{gathered}
```

The superscript $`+`$ denotes the Moore–Penrose pseudoinverse. Among all steps minimizing the predicted squared error, choose the smallest coefficient norm. For $`p=Bz`$, this tie-break minimizes $`p^\top(D^\top D)^+p`$. Moving along a direction with little observed variation is more expensive. The weights define the reference only. The projection uses the ordinary Euclidean inner product.

## 2. Two special cases

**Affinely independent observations.** When $`k=n-1`$, the column space of $`D`$ equals $`a^\perp`$. Since $`Y^\top a=0`$, the minimum-norm solution of $`\min_w\|r_c+Y^\top w\|^2`$ lies in that space. Write $`w=Uz`$. Then $`\|w\|=\|z\|`$ and $`D^\top w=Bz`$. This recovers the previous inverse step with the same reference and retained ranks whenever that step was enabled.

**Full coverage of parameter directions.** The anchored minimum-norm least-squares fit $`Y\approx D\widehat J^\top`$ gives

```math
\widehat J=Y^\top(D^+)^\top=A\Sigma^{-1}V^\top,\qquad
\widehat J B=A .
```

For $`k=d`$, $`B`$ is invertible. The step minimizes $`\|r_c+\widehat Jp\|^2`$. If $`\widehat J`$ has full column rank, this gives the unique undamped Gauss–Newton step. With multiple solutions, minimizing the coefficient norm can differ from minimizing the displacement norm. This equivalence excludes the former ridge term, damping and best-sample reference.

## 3. A local guarantee

Suppose $`r(x)=Jx+b`$ with noiseless observations, exact arithmetic and all nonzero singular values retained. Then $`r_c=r(x_c)`$ and

```math
Y=DJ^\top,\qquad A=JB,\qquad r(x_{\mathrm{trial}})=(I-AA^+)r_c.
```

```math
\|r_c\|_2^2-\|r(x_{\mathrm{trial}})\|_2^2=\|AA^+r_c\|_2^2\geq 0 .
```

Each $`x_i-x_c`$ lies in the range of $`B`$. The raw proposal minimizes the residual norm on the affine hull of the window, so it does at least as well as its best sample. If $`A`$ and $`J`$ have equal rank, the proposal also attains the unconstrained global minimum. It reaches zero precisely when $`r_c`$ lies in the range of $`A`$. Nonlinearity, noise, rank truncation and step limits can change the result. See the [proofs and counterexamples](theory.md).

For example, take $`r(x)=(x_1+x_2-1,\,2)`$. If the observations vary $`x_1+x_2`$, the first channel can be eliminated. The second channel is constant, so the smallest squared error is 4.

## 4. Which directions do the data determine?

**Fit the observations first. Among equally good fits, choose the smallest correction.** For a positive semidefinite $`H`$ with $`g`$ in its range, the minimum-norm undamped step is

```math
q(z)=g^\top z+\tfrac12 z^\top H z,\qquad
z_*=-H^+g,\qquad p=Bz_* .
```

**Signed residuals.** Set $`H=A^\top A`$ and $`g=A^\top r_c`$. The default projection factors $`A`$ directly to avoid the normal equations. For an explicitly undamped metric step, divide only along numerically resolved directions of positive curvature. Starting at $`(1,-1)`$, the shortest displacement satisfying $`x+2y=0.25`$ is $`(0.25,0.5)`$. Appending a zero residual channel leaves it unchanged.

**Scalar scores.** Anchor at the best sample. Fit the scaled score differences $`y_i`$ to normalized displacements $`u_i`$ using isotropic curvature $`\tau I`$ and a symmetric correction $`S`$.

```math
\min_{b,\tau,S}\sum_i\left[y_i-b^\top u_i-\tfrac12 u_i^\top(\tau I+S)u_i\right]^2
+\frac{\rho}{2n}\|S\|_F^2 .
```

The weight $`\rho`$ is `gn_ridge`. At zero, minimize fitting error first, then choose the smallest $`\|S\|_F`$. For example, samples confined to the two coordinate axes leave the mixed term undetermined. The minimum-norm fit sets it to zero.

Why do pairwise inner products suffice? Write $`T_i=(u_i^\top,\|u_i\|^2/2)`$. The optimal correction has the form $`S=\sum_i\alpha_i u_i u_i^\top`$ with $`T^\top\alpha=0`$. Thus $`\mathrm{tr}\,S=0`$ and $`\tau`$ accounts for all isotropic curvature. Substituting $`S`$ gives the kernel $`K_{ij}=(u_i^\top u_j)^2/2`$. At $`\rho=0`$ the anchor gives a zero equation, so the implementation uses least squares to handle dependencies. For the step, set $`B=I`$, retain positive curvature and the corresponding gradient components, then apply the damping specified by `gn_lambda`.

**Steps and exploration.** A step can leave undetermined directions untouched. Exploration must also assign them variance. With full parameter coverage, the residual model guides exploration with $`(\widehat J^\top\widehat J+\lambda I)^{-1}`$, normalized to the trace of the host distribution. A singular metric with exploration damping disabled leaves the native draws in place. These statements concern the local model only.

## 5. Spending the next evaluation

Write $`M=BA^+`$ and $`p(x,r)=x-Mr`$ before clipping. Start at $`(x_c,r_c)`$. Given changes $`\Delta x`$ and $`\Delta r`$ across two points, the smallest change to $`M`$ in Frobenius norm satisfying $`M_+\Delta r=\Delta x`$ is

```math
M_+=M+\frac{(\Delta x-M\Delta r)\Delta r^\top}{\|\Delta r\|^2}.
```

Each row has one inner-product constraint, so its shortest correction is parallel to $`\Delta r`$. With $`p_t=x_t-Mr_t`$, applying this update only requires the last two raw predictions.

```math
x_{\mathrm{next}}=p_t-(p_t-p_{t-1})\frac{\Delta r^\top r_t}{\|\Delta r\|^2}.
```

The first pair consists of the weighted reference and the first evaluated proposal. On nonlinear problems the reference residual is a weighted average of past observations. No evaluation at the reference is assumed. Subsequent pairs use consecutive evaluated points. Each correction uses the latest secant relative to the original inverse for this generation. Older updates do not accumulate. A zero denominator ends the sequence. The same box and CMA-ES step limits apply to every proposal.

A sequential proposal earns another evaluation only when it strictly improves the best score observed so far. Counting the first proposal, at most $`\lfloor N/2\rfloor`$ slots in the default population are used for local steps. A miss, a missing result or an order mismatch leaves the remaining samples intact. An explicit candidate fraction or multiple sampler workers disable sequential corrections. Once the fit spans parameter space, guided samples default to the bounded first proposal as their center. Native CMA-ES samples still use the distribution mean.

The evaluation budget stays fixed. Noisy scores can still misrank candidates. For affine residuals the secant correction acts as two successive orthogonal projections, as shown in the [theory note](theory.md). See also the [paired results and failure cases](../benchmarks/feedback.md).

## 6. Implementation and tests

[The solver](../janus_optuna/_geometry.py) uses a Cholesky check on the shifted Gram matrix of sample differences to certify affine independence when $`n\le d`$. If certified, the first special case in section 2 skips the parameter SVD. Otherwise the solver uses both compact factorizations. It thresholds the singular values of $`D`$ and $`U^\top Y`$ at $`\epsilon\max(\mathrm{shape}(S))\|S\|_F`$ using $`S=D`$ and $`S=Y`$ respectively. Measuring the second tolerance before projection keeps roundoff from masquerading as an observable direction.

[Tests](../tests/test_residual_step.py) compare with an independent dense projector, the two special cases, changes in units, orthogonal residual transforms, repeated inputs, constant channels and unreachable targets. [The sampler](../janus_optuna/_engine.py) retains the original step limit, parameter bounds and evaluation budget.
