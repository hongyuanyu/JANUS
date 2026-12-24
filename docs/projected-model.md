# How JANUS proposes a point from past evaluations

[中文](projected-model.zh-CN.md) · [Step derivations](theory.md) · [Providing residuals](residuals.md) · [Benchmarks](../benchmarks/README.md)

For continuous single-objective search, JANUS uses the same coefficients to describe a parameter displacement and its predicted residual change. This lets it take a step along sampled directions before there are enough observations to estimate a full Jacobian.

Consider the residual $`F(x)=(x_1+x_2-1,\,2)`$. If only $`x_1`$ varies in the window and $`x_2`$ stays at zero, the model can find $`(1,0)`$ along the first direction. The second residual is always 2, so the squared loss of 4 is already minimal.

## The first step from signed residuals

[`fit_projected`](../janus_optuna/_geometry.py) reads normalized parameters $`x_i`$ and signed residuals $`r_i`$ from the window. Inverse-norm weights give each observation an equal-length contribution to the reference residual. The solver skips the step if it finds a zero residual or no discernible response direction.

```math
a_i=\frac{\|r_i\|^{-1}}{\sum_j\|r_j\|^{-1}},\quad
x_c=\sum_i a_i x_i,\quad r_c=\sum_i a_i r_i.
```

Stack $`x_i-x_c`$ and $`r_i-r_c`$ as rows of $`D`$ and $`Y`$. Form $`U`$ from the numerically resolved left singular vectors of $`D`$. For any coefficient vector $`z`$, $`Bz`$ gives a displacement and $`Az`$ gives the corresponding predicted change in residuals.

```math
B=D^\top U,\qquad A=Y^\top U.
```

JANUS chooses coefficients that minimize $`\|r_c+Az\|^2`$ over the retained directions. Among ties it takes the solution with the smallest Euclidean norm. The superscript $`+`$ denotes the pseudoinverse.

```math
z_*=-A^+r_c,\qquad x_+=x_c+Bz_*.
```

When the sample displacements span parameter space, $`B`$ is invertible and the estimated Jacobian is $`\widehat J=AB^{-1}`$. JANUS also uses it to shape part of the population, sampling more narrowly along directions where the residuals change rapidly.

## When to refine a proposal

The [sampler](../janus_optuna/_engine.py) applies bounds and step limits before replacing the first member of the population with the proposal. In default sequential evaluation, JANUS spends the next evaluation on a correction only if the new point strictly improves the best score seen so far.

Write $`M=BA^+`$ and $`p_i=x_i-Mr_i`$. The first correction uses the weighted reference and the newly evaluated point. Later corrections use the two most recent evaluations. With $`v=r_1-r_0`$, `Projection.refine` gives

```math
p=p_1-(p_1-p_0)\frac{v^\top r_1}{\|v\|^2}.
```

The map $`M`$ stays fixed within the generation. Corrections stop if $`v=0`$. The first step and its corrections together use at most half the population. In batch evaluation, all points in the batch are chosen before feedback arrives.

## Scalar scores

JANUS fits the score directly as a function of the parameters. For $`d`$ continuous parameters, `fit_scalar` tries a quadratic fit centered at the best sample once the window contains at least $`d+2`$ samples. It takes a damped step along directions of positive curvature. When there are too few observations or the quadratic fit is unusable, the default solver tries a linear fit.

[Projection tests](../tests/test_residual_step.py) · [Feedback tests](../tests/test_feedback.py) · [Step derivations](theory.md)
