# One JANUS residual step

[中文](theory.zh-CN.md) · [Local model](projected-model.md) · [Implementation](../janus_optuna/_geometry.py) · [Numerical checks](../tests/test_theory.py)

We study a single proposal for minimizing $`\|F(x)\|^2`$ from a window of signed residuals. Sections 1 and 2 assume an affine map $`F(x)=Jx+b`$, noiseless observations, exact arithmetic, all nonzero singular values retained and no clipping of the proposal. Section 3 accounts for nonlinearity, noise and step limits.

## 1. How much error can one projection remove?

Let $`x_c,r_c`$ be the weighted means of the parameters and residuals. The rows of $`D,Y`$ are $`(x_i-x_c)^\top,(r_i-r_c)^\top`$, respectively. The columns of $`U`$ form an orthonormal basis for the column space of $`D`$. Write $`+`$ for the pseudoinverse. The proposal from `fit_projected` is

```math
\begin{gathered}
B=D^\top U,\quad A=Y^\top U,\quad M=BA^+,\\[4pt]
x_+=x_c-Mr_c,\qquad P=AA^+.
\end{gathered}
```

**The proposal minimizes the squared residual norm on the affine hull of the samples.** For every $`x`$ in that hull,

```math
\boxed{\|F(x)\|^2-\|F(x_+)\|^2=\|J(x-x_+)\|^2.}
```

**Derivation.** Since $`F`$ is affine, we have $`r_c=F(x_c)`$ and $`Y=DJ^\top`$, hence $`A=JB`$ and $`JM=P`$. Thus $`F(x_+)=(I-P)r_c`$ is orthogonal to the column space of $`A`$. Since $`D=UU^\top D`$, the columns of $`B`$ span the sample displacements. The affine hull consists of all points of the form $`x=x_c+Bz`$. Residual differences between any two points in this hull belong to the column space of $`A`$. Squaring both sides of $`F(x)=F(x_+)+J(x-x_+)`$ gives the identity.

Choose the best sample in the window for $`x`$. The right side gives the exact decrease in loss from that sample. If $`A`$ and $`J`$ have equal rank, their column spaces coincide and the result holds over the whole parameter space. For example, if there are 100 parameters and $`J`$ has rank 3, four samples cover all three response directions whenever $`r_2-r_1,r_3-r_1,r_4-r_1`$ are linearly independent.

## 2. What changes after feedback?

`Projection.refine` uses two records $`(x_0,r_0),(x_1,r_1)`$. The first correction uses $`(x_c,r_c)`$ as the earlier record. Set $`v=r_1-r_0\ne 0`$ and $`p_i=x_i-Mr_i`$. The corrected point is

```math
\theta=\frac{v^\top r_1}{\|v\|^2},\quad
\bar r=r_1-\theta v,\quad
p=p_1-\theta(p_1-p_0).
```

**Derivation.** Since $`JM=P`$, we have $`F(p_i)=(I-P)r_i`$. Taking the affine combination gives $`F(p)=(I-P)\bar r`$. The vector $`\bar r`$ is orthogonal to $`v`$, and $`P`$ is an orthogonal projector. Expanding the squared norms for these two projections gives

```math
\|r_1\|^2-\|F(p)\|^2
=\frac{(v^\top r_1)^2}{\|v\|^2}+\|P\bar r\|^2.
```

If both records lie in the original affine hull, both differences $`r_i-r_c`$ belong to the column space of $`A`$. Then $`F(p)=F(x_+)`$. A correction within that hull cannot improve on the minimum already attained by the first step.

## 3. How far can the evaluated residual be from the prediction?

Return to the first projection. Let $`r_i=F(x_i)+e_i`$ with $`\|e_i\|\le\nu_i`$. Write $`a`$ for the normalized weights and set $`w=-UA^+r_c`$. Expanding the centered displacements gives a common set of coefficients for the proposal and its prediction.

```math
\begin{gathered}
c_i=a_i+w_i-a_i\sum_j w_j,\qquad \sum_i c_i=1,\\[4pt]
x_+=x_c+D^\top w=\sum_i c_i x_i,\quad
\widehat r=r_c+Y^\top w=\sum_i c_i r_i.
\end{gathered}
```

Let $`y`$ be the point evaluated after applying bounds and step limits. If the Jacobian of $`F`$ is $`L`$-Lipschitz along each segment from $`y`$ to a sample, then

```math
\|F(y)-\widehat r\|\le
\|J(y)(y-x_+)\|+\sum_i |c_i|
\left(\nu_i+\tfrac L2\|x_i-y\|^2\right).
```

**Derivation.** Expand each $`F(x_i)`$ to first order at $`y`$. Integration along the segment bounds the remainder by $`L\|x_i-y\|^2/2`$. Summing with coefficients $`c_i`$ gives constant term $`F(y)`$ and linear term $`J(y)(x_+-y)`$. Apply the triangle inequality to the remainders and observation errors.

The first term measures the effect of modifying the step. If every observation error is at most $`\nu`$, the noise contribution is bounded by $`\nu\sum_i|c_i|`$. Extrapolation can make this sum large, so even small measurement errors can materially change the prediction.
