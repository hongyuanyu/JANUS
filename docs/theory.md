# Mathematical properties of JANUS

[中文](theory.zh-CN.md) · [Model and algorithm](projected-model.md) · [Numerical checks](../tests/test_theory.py)

**The observations determine which errors can be removed. The geometry of the sample determines how sensitive the step is to noise.** For an affine residual of rank three in 100 variables, four well-placed observations suffice to construct a global least-squares solution. Four nearly coincident sites can make that calculation extremely sensitive to measurement error.

| Question | Result | Main assumptions |
|---|---|---|
| Where does the first step land? | At a least-squares solution on the affine hull of the samples | Affine residual, no noise or clipping |
| How many observations give full response coverage? | At least $`r+1`$ for rank $`r`$ | The mapped sample differences must span the entire response range |
| When is the local error second order? | One projected step has active error $`O(h^2+\nu)`$ | Near a root, good coverage, bounded coefficients, small step modification |
| Can scalar data identify curvature? | $`d+2`$ suitable sites identify an isotropic quadratic | Full trend rank, with damping applied separately |
| Does the best value converge globally? | Almost surely under persistent exploration | Continuous scalar objective on a compact box, infinitely many complete joint batches |

Sections 1–4 analyze local proposals from [fit_projected and Projection.refine](../janus_optuna/_geometry.py). Loss is the sum of squared signed residuals, as for vector objectives in [minimize](../janus_optuna/_minimize.py). A decrease in this loss need not improve a separate application score. We assume exact arithmetic and retain every nonzero singular value unless otherwise noted. Sections 5 and 6 concern the scalar model and stagnation recovery. The ranks, smoothness constants and noise bounds below are analysis quantities. Users do not supply them.

## 1. One set of coefficients for both spaces

Stack $`n`$ parameter vectors and observed residuals as rows of $`X\in\mathbb R^{n\times d}`$ and $`R\in\mathbb R^{n\times m}`$. For nonzero residuals use $`a_i\propto 1/\|r_i\|_2`$, normalized to sum to one. Zero observed residual already attains the lower bound on observed squared loss. The implementation skips local fitting for constant observations or an empty numerical range.

```math
\begin{gathered}
C=I-\mathbf1a^\top,\quad D=CX,\quad Y=CR, \\[4pt]
x_c=X^\top a,\quad r_c=R^\top a.
\end{gathered}
```

Let $`U`$ have orthonormal columns spanning the column space of $`D`$. Three matrices describe the raw step.

```math
B=D^\top U,\quad A=Y^\top U,\quad M=BA^+,\qquad
x_+=x_c-Mr_c.
```

**Proposition 1 (shared coefficients).** Put $`z=-A^+r_c`$ and $`P=AA^+`$. Then

```math
\boxed{
\begin{gathered}
c=a+C^\top Uz,\qquad \mathbf1^\top c=1, \\[4pt]
x_+=X^\top c,\qquad \widehat r=R^\top c=(I-P)r_c.
\end{gathered}
}
```

**Proof.** The sum follows from $`C\mathbf1=0`$. Multiplication by $`X^\top`$ and $`R^\top`$ gives $`x_c+Bz`$ and $`r_c+Az`$. The latter is the predicted residual. Negative coefficients allow extrapolation beyond the convex hull. In the fast path for affinely independent sites, $`\mathrm{col}\,D=a^\perp`$ contains every column of $`Y`$, so the minimum-norm solution in sample coordinates already lies in this space.

**Invariances.** Replacing $`U`$ by $`UO`$ right-multiplies $`A`$ and $`B`$ by the same orthogonal matrix $`O`$, leaving $`M`$ unchanged.

- Permuting the observations just permutes $`c`$.
- Under $`x'=Tx+t`$ with invertible $`T`$, $`D'=DT^\top`$ has the same column space. Keeping $`U`$ gives $`B'=TB`$ and $`x'_+=Tx_++t`$.
- Under $`r'=sQr`$ with $`s\ne0`$ and $`Q^\top Q=I`$, weights are unchanged, $`A'=sQA`$ and $`(A')^+=A^+Q^\top/s`$. Thus the proposal is invariant to common rescaling, orthogonal mixing and appending zero channels.

These results compare corresponding windows. Rescaling individual channels can change the loss. Numerical rank, box constraints, population sampling and coordinate probes can all affect the full trajectory.

## 2. Affine optimality and sample requirements

**Theorem 2A (affine-hull optimality).** Suppose $`F(x)=Jx+b`$ is observed without noise and the model produces a raw proposal. Write $`\mathcal H=\mathrm{aff}\,\{x_1,\ldots,x_n\}`$. For every $`x\in\mathcal H`$,

```math
\boxed{\|F(x)\|^2=\|F(x_+)\|^2+\|J(x-x_+)\|^2.}
```

**Proof.** Since $`Y=DJ^\top`$, we have $`A=JB`$ and $`F(x_+)=(I-P)r_c`$. The weights sum to one, so $`\mathcal H=x_c+\mathrm{col}\,B`$. Thus $`J(x-x_+)`$ lies in $`\mathrm{col}\,A`$ and is orthogonal to $`F(x_+)`$. Expand the squared norm of their sum.

For the best sample in the window, the last term measures the exact gain over that sample. If $`\mathrm{rank}\,A=\mathrm{rank}\,J=r`$, the two ranges coincide and the identity holds on all of parameter space. This gives an unconstrained global least-squares solution even when zero residual is unattainable.

**Cost of truncation.** If only some parameter and response modes are retained, let $`\widetilde B`$ be the retained parameter basis multiplied by the matrix of retained right singular vectors of the response. Write $`\widetilde P`$ for the orthogonal projector onto $`\mathrm{col}\,(J\widetilde B)`$. Treat truncation as exact subspace selection, ignoring other roundoff errors. The same proof applies on $`x_c+\mathrm{col}\,\widetilde B`$. Since the retained response space is nested in the original one, the truncated step $`\widetilde x_+`$ satisfies

```math
\|F(\widetilde x_+)\|^2-\|F(x_+)\|^2=\|(P-\widetilde P)r_c\|^2 .
```

This measures exactly the removable residual energy lost by discarding directions. Some samples may lie outside the smaller affine space, so the truncated step can lose to the best sample.

**Coverage.** Since $`\mathrm{rank}\,A\le\mathrm{rank}\,D\le n-1`$, covering the full response range requires $`n\ge r+1`$. This suffices almost surely if the joint sample distribution has a density in the ambient space. Indeed, choose $`r`$ displacements with independent images under $`J`$. Some $`r`$-rowed minor of the mapped differences is then a nonzero polynomial in the sample coordinates. Its zero set has volume zero. Repeated points and clipping can violate the density hypothesis.

**Theorem 2B (exact query complexity).** Consider all unknown affine residuals with Jacobian rank $`1\le r\le\min(d,m)`$. Each query returns the entire signed residual. An algorithm may choose sites adaptively and return an unevaluated point. Assume exact arithmetic and unrestricted parameters. The task is to return a global least-squares solution for each fixed instance.

| Sampling rule and guarantee | Necessary and sufficient queries |
|---|---|
| Randomized, almost sure success for each fixed instance | $`r+1`$ |
| Deterministic, guaranteed success on all instances | $`d+1`$ |

The upper bounds follow from joint sampling with a density and from any $`d+1`$ affinely independent sites, respectively, using Theorem 2A. If a zero residual has been observed, simply return its site. For the lower bounds it suffices to consider instances with a root.

**Randomized lower bound.** Use $`w(x)=(x_1,\ldots,x_r,1)^\top`$ and $`F(x)=Hw(x)`$ with extra outputs padded by zeros. Draw the $`r\times(r+1)`$ entries of $`H`$ independently from a standard normal distribution. The first $`r`$ columns form an invertible matrix almost surely, so the rank is $`r`$ and a root exists.

Fix the algorithm's independent random seed. A query reveals the action of $`H`$ on the span of the query vectors so far. Conditional on the history, the action on its orthogonal complement remains standard Gaussian. This follows inductively since the next vector is determined by the history, and Gaussian components along its new direction and the remaining orthogonal complement are independent. During the first $`r`$ queries each new independent direction has a nondegenerate conditional output density. Almost surely its image lies outside the previous output span of dimension at most $`r-1`$. Thus $`H`$ is injective on the queried span almost surely.

If the returned point's $`w`$ belongs to that span, it is nonzero, so $`Hw\ne0`$. Otherwise $`Hw`$ has a nondegenerate conditional density, again giving zero probability of an exact root. Averaging over instances and seeds rules out almost sure success for every fixed instance with at most $`r`$ queries.

**Deterministic lower bound.** Starting at the first query $`x_0`$, orthogonalize successive displacements and keep the first $`r-1`$ independent unit directions $`q_i`$. Return the projections onto these directions, zeros for undetermined components and 1 in component $`r`$. New directions are orthogonal to earlier displacements, preserving all earlier answers. After at most $`d`$ queries, displacements span at most $`d-1`$ dimensions. Complete any missing $`q_i`$ and choose a unit vector $`v`$ orthogonal to every displacement and every $`q_i`$. Two possible models share the first $`r-1`$ rows and have last active component

```math
1+v^\top(x-x_0)\qquad\text{or}\qquad 1-v^\top(x-x_0).
```

Both have rank $`r`$ and identical transcripts, yet their root sets are disjoint. A deterministic algorithm returns the same answer on both, failing on at least one.

These thresholds concern exact solutions with full residual observations. Particular instances or approximate solutions can require fewer queries. Confirming the proposed score costs another evaluation. Batch scheduling, bounds and numerical rank affect the actual budget.

**Why keep the signs?** Observing $`F_1(x)=1+x`$ or $`F_2(x)=1-3x`$ at 0 and 1 yields identical squared losses $`(1,4)`$, yet their roots are $`-1`$ and $`1/3`$. The signed readings $`(1,2)`$ and $`(1,-2)`$ distinguish them. Interpolating the two scores alone cannot recover the missing sign.

**Clipping and nonlinearity counterexamples.** On $`[0,1]^2`$ let $`F(x)=(x_1+2x_2-3,x_1-2)`$ with sites $`(0,0),(1,0),(1,1)`$. The raw solution is $`(2,1/2)`$. Clipping to $`(1,1/2)`$ gives squared loss 2 versus the best sample's 1. Nonlinearity alone can also break the result. For $`F(x)=1+x^2`$, observations at 0 and 1 predict a secant root at $`-1`$, with actual residual 2.

## 3. Feedback, noise and step limits

**Proposition 3 (two projections).** Keep the generation's original inverse $`M`$. Take successive records $`(x_0,r_0),(x_1,r_1)`$, allowing the weighted anchor as record zero for the first refinement. For $`v=r_1-r_0\ne0`$ define

```math
\theta=\frac{v^\top r_1}{\|v\|^2},\qquad
\bar x=x_1-\theta(x_1-x_0),\qquad \bar r=r_1-\theta v .
```

The [least-change secant formula](projected-model.md) gives exactly $`p=\bar x-M\bar r`$. Under Theorem 2A, even for records outside the original affine hull,

```math
\begin{gathered}
F(p)=(I-P)\left(I-\frac{vv^\top}{\|v\|^2}\right)r_1, \\[4pt]
\|r_1\|^2-\|F(p)\|^2=
\frac{(v^\top r_1)^2}{\|v\|^2}+\|P\bar r\|^2 .
\end{gathered}
```

**Proof.** Expanding $`p`$ gives the affine combination of two raw predictions used in the code. Affinity yields $`F(\bar x)=\bar r`$, and $`JM=P`$. Apply Pythagoras twice. The projections need not commute. Since $`\bar r`$ is the shortest vector on the line through the two residuals, the result also does at least as well as $`r_0`$. If both sites lie in $`\mathcal H`$, then $`F(p)=F(x_+)`$. Indeed, $`\bar x\in\mathcal H`$, so $`F(\bar x)-r_c`$ lies in $`\mathrm{col}\,A`$ and the last projection removes it.

**Proposition 4 (error at the evaluated point).** Let $`r_i=F(x_i)+e_i`$, $`\|e_i\|\le\nu_i`$. Represent the raw proposal and predicted residual with shared coefficients $`p=\sum c_i x_i`$, $`\widehat r=\sum c_i r_i`$, $`\sum c_i=1`$. For the first step use Proposition 1. For feedback, start with $`(1-\theta,\theta)`$ on records $`(1,0)`$, then add $`-C^\top U A^+\bar r`$ to the original window coefficients. Expand the anchor using $`a`$ and combine repeated records.

Let $`y`$ be the site actually evaluated after [box and step limits](../janus_optuna/_engine.py). If $`F`$ has an $`L`$-Lipschitz Jacobian on the convex hull of these observations and $`y`$, then

```math
\boxed{\|F(y)-\widehat r\|\le
\|J(y)(y-p)\|+\sum_i |c_i|
\left(\nu_i+\tfrac L2\|x_i-y\|^2\right).}
```

**Proof.** Expand each $`F(x_i)`$ at $`y`$. The weighted constant and linear terms are $`F(y)`$ and $`J(y)(p-y)`$. Integration along the segment bounds each remainder by $`L\|x_i-y\|^2/2`$. Apply the triangle inequality to noise and remainders. This argument never evaluates $`F(p)`$, even if $`p`$ lies outside the domain.

The bound holds pointwise even when $`c`$ depends on noisy data. Write its right side as $`E`$. If $`\|\widehat r\|+E\lt \min_i(\|r_i\|-\nu_i)`$, the new point strictly improves on all compared sites in true residual norm. This is an analytical criterion when the constants are unknown. Uniform noise contributes at most $`\nu\|c\|_1`$. Also $`\|M_+-M\|_F=\|\Delta x-Mv\|/\|v\|`$. Nearly identical residuals can amplify measurement error even after a record improvement.

**Counterexample with vanishing noise.** Let $`F(x)=x`$, take sites $`h,h+h^2`$ and record $`h,h+h^3`$ with $`0\lt h\lt 1`$. Only the second observation has error, of size $`h^2(1-h)`$. The secant slope is $`h`$, giving a predicted root $`h-1`$. Both sites converge to the true root as $`h\to0`$, yet the prediction tends to $`-1`$. The second coefficient is $`-1/h^2`$, so the noise term in Proposition 4 equals the actual error $`1-h`$. The spacing relative to the distance to the root tends to zero. The next section excludes precisely this kind of degeneracy.

## 4. Local convergence for nonlinear residuals

**Theorem 5 (one-step error in active coordinates).** Suppose locally $`F(x)=G(V^\top x)`$, where $`V\in\mathbb R^{d\times r}`$ has orthonormal columns. The ordinary full-dimensional case takes $`V=I`$. Let $`G(u_*)=0`$, with $`J_*=G'(u_*)`$ of full column rank and smallest singular value $`\mu\gt 0`$. Assume $`G'`$ is $`L`$-Lipschitz on a ball about the root containing all active sample coordinates. Write

```math
\begin{gathered}
h=\max_i\|V^\top x_i-u_*\|\gt 0,\quad \nu=\max_i\nu_i, \\[4pt]
\eta=\nu+Lh^2/2,\quad W=V^\top B .
\end{gathered}
```

Assume the window covers the active directions with $`\sigma_r(W)\ge\gamma\sqrt n\,h`$ for $`\gamma\gt 0`$. For the first proposal in Proposition 1 and the limited step $`y`$,

```math
\boxed{\|V^\top y-u_*\|\le \|V^\top(y-x_+)\|
+\frac{2\eta}{\mu}\left(1+\gamma^{-1}+\sqrt n\,\|z\|\right).}
```

**Proof.** Set $`e_c=V^\top x_c-u_*`$, so $`\|e_c\|\le h`$. Taylor expansion at the root and centering as in Section 1 give

```math
\begin{gathered}
r_c=J_*e_c+b_c,\qquad A=J_*W+E, \\[4pt]
\|b_c\|\le\eta,\qquad \|E\|_2\le 2\sqrt n\,\eta .
\end{gathered}
```

Each remainder including noise has norm at most $`\eta`$. Subtracting its weighted mean raises the bound to $`2\eta`$. The Frobenius norm bounds the spectral norm, giving the final estimate. Compare with $`z_0=-W^+e_c`$, for which $`Wz_0=-e_c`$ and $`\sqrt n\|z_0\|\le1/\gamma`$. Least-squares optimality gives

```math
\|r_c+Az\|\le\|r_c+Az_0\|\le (1+2/\gamma)\eta .
```

Subtracting $`b_c+Ez`$ from $`r_c+Az`$ leaves $`J_*(e_c+Wz)`$, of norm at least $`\mu\|V^\top x_+-u_*\|`$. Apply the triangle inequality and add the effect of the step limit.

**When are coefficients automatically bounded?** If $`\mathrm{rank}\,A=r`$ and $`2\eta\lt \mu\gamma h`$, then

```math
\sqrt n\,\|z\|\le\frac{\|J_*\|_2 h+\eta}{\mu\gamma h-2\eta}.
```

On the $`r`$-dimensional row space of $`W`$, every unit vector has image under $`A`$ of norm at least $`\sqrt n(\mu\gamma h-2\eta)`$. The singular value min-max principle gives this lower bound for $`\sigma_r(A)`$. It is also the smallest nonzero singular value here. Apply $`\|r_c\|\le\|J_*\|_2 h+\eta`$. If $`\min(m,\mathrm{rank}\,D)=r`$, the strict inequality already guarantees the required rank. Additional weak directions in $`A`$ would leave the pseudoinverse uncontrolled by this estimate.

**From a step to a rate.** If $`\gamma`$ stays bounded away from zero, $`\sqrt n\|z\|`$ is uniformly bounded and the step modification in active coordinates is $`O(h^2+\nu)`$, the new error is $`O(h^2+\nu)`$. With no noise and $`\mathrm{rank}\,A=r`$, the coefficient bound holds automatically for sufficiently small $`h`$. Fixed noise can obscure directions as the window shrinks.

Now assume noiseless observations and a sequence of evaluated first proposals satisfying these conditions uniformly. Suppose the incumbent $`b_t`$ before each such evaluation stays near the root in active coordinates and $`h_t\le C_0\|V^\top b_t-u_*\|`$. Then between those evaluations the best residual obeys

```math
\|F(b_{t+1})\|\le K\|F(b_t)\|^2 .
```

Taylor expansion near the root gives $`\mu\|u-u_*\|/2\le\|G(u)\|\le C_1\|u-u_*\|`$. Apply the lower bound to $`b_t`$, the upper bound to the trial and retain the best observation. This yields a uniform $`K`$ and local quadratic convergence for sufficiently small initial residual. The scheduler does not guarantee shrinking, well-spread windows or such a proposal every generation. This result does not address general nonlinear problems with nonzero minimum residual.

## 5. What scalar scores can identify

Use the normalized displacements $`u_i`$ and score differences $`y_i`$ of the [scalar model](projected-model.md), with the best sample at the origin. Put $`T_i=(u_i^\top,\|u_i\|^2/2)`$, $`\beta=(b,\tau)`$, and define $`(\mathcal L S)_i=u_i^\top S u_i/2`$ on symmetric matrices.

**Proposition 6 (sample geometry and minimum norm).** $`T`$ has full column rank exactly when the sites affinely span the space and do not lie on a common sphere. At least $`d+2`$ sites are needed. For full trend rank and any $`\rho\ge0`$, the implementation solves

```math
\begin{pmatrix}
2\mathcal L\mathcal L^*+(\rho/n) I & T \\ T^\top & 0
\end{pmatrix}
\begin{pmatrix}\alpha\\\beta\end{pmatrix}
=\begin{pmatrix}y\\0\end{pmatrix},\qquad S=2\mathcal L^*\alpha .
```

At $`\rho=0`$, solve in the least-squares sense. This selects the minimum Frobenius norm correction $`S`$ among best fits, even for conflicting scores at repeated sites.

**Proof.** If $`T\beta=0`$ for $`\beta\ne0`$, then $`\tau=0`$ puts all sites in a hyperplane through the origin. Otherwise completing the square gives a sphere through the origin. The converses follow by writing the corresponding equations. Since the anchor gives a zero row, at least $`d+1`$ other rows are required.

Under the Frobenius inner product, $`2\mathcal L^*\alpha=\sum_i\alpha_i u_i u_i^\top`$. Thus the kernel entries are $`(u_i^\top u_j)^2/2`$. For positive regularization the system encodes stationarity for $`\|y-T\beta-\mathcal L S\|^2+\rho\|S\|_F^2/(2n)`$. It is nonsingular because the homogeneous equations give $`2\|\mathcal L^*\alpha\|_F^2+(\rho/n)\|\alpha\|^2=0`$ and $`T`$ has full column rank.

At zero regularization the same argument gives precisely the null vectors $`(w,0)`$ with $`T^\top w=0`$ and $`\mathcal L^*w=0`$. The system is symmetric, so least squares first projects $`y`$ onto $`\mathrm{col}\,T+\mathrm{range}\,\mathcal L`$ and then solves exactly. Any change preserving the fit satisfies $`T\Delta\beta+\mathcal L\Delta S=0`$, hence $`\langle S,\Delta S\rangle_F=-2\alpha^\top T\Delta\beta=0`$. This proves minimality. Also $`T^\top\alpha=0`$ implies $`\mathrm{tr}\,S=0`$.

**Corollary.** Full trend rank suffices to recover an isotropic positive definite quadratic for every $`\rho\ge0`$, since $`S=0`$ fits exactly. For a general positive definite quadratic, exact recovery holds at zero regularization when the anchored design of all linear and quadratic monomials has full column rank. This requires at least $`(d+1)(d+2)/2`$ samples.

Let $`H`$ be the recovered positive definite Hessian in original parameter coordinates and normalized score units, and suppose all modes pass numerical screening. Starting at the best sample $`x_b`$, the unclipped damped proposal obeys

```math
\begin{gathered}
x_+-x_*=\lambda(H+\lambda I)^{-1}(x_b-x_*), \\[4pt]
\|x_+-x_*\|\le\frac{\lambda}{\lambda+\lambda_{\min}(H)}\|x_b-x_*\| .
\end{gathered}
```

Substitute $`\nabla f(x_b)=H(x_b-x_*)`$. Zero damping reaches the unconstrained minimum in one step. Automatic damping uses $`10^{-6}\lambda_{\max}(H)`$, leaving $`1/1000001`$ of the initial error in the isotropic case. Ill conditioning can give much weaker contraction.

## 6. What global probes guarantee

**Proposition 7 (hitting probability given opportunities for joint probes).** Consider noiseless scalar minimization on a continuous box normalized to $`[0,1]^d`$. Let $`f`$ be continuous with minimum $`f_*`$. For any $`\delta\gt 0`$, the set $`\{x:f(x)\le f_*+\delta\}`$ contains an axis-aligned box of volume $`p\gt 0`$, including when a minimizer is on the boundary.

[Stagnation recovery](../janus_optuna/_restart.py) uses randomized [Latin hypercube sampling](https://www.tandfonline.com/doi/abs/10.1080/00401706.1979.10489755) during joint probes. Suppose each batch uses $`N\ge2`$ sites and fresh independent random draws. Write $`K_T`$ for the number of complete joint batches executed by evaluation budget $`T`$. For every positive integer $`k`$,

```math
q=\frac{Np}{1+(N-1)p},\qquad
\boxed{\Pr(f_{\mathrm{best},T}-f_*\gt \delta)
\le \Pr(K_T\lt k)+(1-q)^k.}
```

**Proof.** Fix the history before a batch. Each row is uniform, with dependence across rows. In one coordinate write $`w_j`$ for the fraction of stratum $`j`$ covered by the target interval. Two rows sample strata without replacement. Their probability of both falling in the interval is

```math
\frac{(\sum_j w_j)^2-\sum_j w_j^2}{N(N-1)}
\le \left(\frac{\sum_j w_j}{N}\right)^2 .
```

Independent columns imply a pairwise hit probability at most $`p^2`$. If $`H`$ counts hits, $`\mathbb E H=Np`$ and $`\mathbb E H^2\le Np+N(N-1)p^2`$. Cauchy–Schwarz applied to $`H\mathbf1_{\{H\gt 0\}}`$ gives $`\Pr(H\gt 0)\ge q`$.

The decision to run and count a full batch must precede its random draws. Inducting over batches bounds the probability that the first $`k`$ batches all occur and all miss by $`(1-q)^k`$. Add the probability of fewer than $`k`$ batches. Conditioning directly on the final batch count could introduce selection bias.

If infinitely many batches occur almost surely, let $`T`$ and then $`k`$ tend to infinity. Taking $`\delta=1/j`$ and using monotonicity gives almost sure convergence of the best value to $`f_*`$. The implementation may enter joint probing only after stagnation and unsuccessful earlier probes. With large populations the probe phase can even contain fewer than four batches. The bound yields no unconditional global rate or total evaluation bound for the default algorithm.

## Relation to existing methods

[DFO-GN](https://arxiv.org/abs/1710.11005) analyzes first-order stationarity using residual interpolation and a trust region. [Random subspace methods](https://arxiv.org/abs/2102.12016) study subspace selection and worst-case complexity. [Least-change secant updates](https://www.math.unm.edu/~vageli/courses/Ma576/Broyden/dennis_schnabel79.pdf) give the classical background for the feedback formula. The arguments here concern JANUS window coefficients, individual proposals and conditional exploration. Transferring complexity results would require checking the respective model quality and step rules.
