# Why a clean reward log can hide a sign reversal

A log of lengths and rewards can reveal a change in the distribution of training examples. Even an infinite log at one policy cannot, in general, tell which way the expected update points. A second question is whether racing could still be following the gradient of some other scalar objective. The same four-action policy gives a counterexample, even if we allow a different positive learning rate at every point.

Run `python -m hedge.field` with NumPy. The [calculation](../hedge/field.py) enumerates all 65,536 ordered pools for the example below using the [training coefficients](../hedge/estimator.py). The [tests](../tests/test_field.py) independently perturb the probabilities and recompute the entire field with [multinomial integration](../hedge/blocks.py).

## Two policies with exactly the same logs

An action specifies one of two durations and a binary reward. The verifier and duration of each of the four actions are fixed. Use three coordinates to parametrize the action probabilities.

| Action | Probability |
|---|---:|
| Fast success | $x(q+d)$ |
| Fast failure | $x(1-q-d)$ |
| Slow success | $(1-x)q$ |
| Slow failure | $(1-x)(1-q)$ |

Here $x$, $q$, and $q+d$ lie strictly between zero and one. Launch $n$ i.i.d. actions and keep the fastest $k$, breaking ties independently. When $d=0$, duration and reward are independent and the retained success count has exactly the same $\mathrm{Bin}(k,q)$ distribution as under Preselect. Independence is asserted at this point. Conditional success rates are free to separate nearby.

For $n=8,k=4$ start at $x=q=1/2,d=0$. Compare two scalar policies through these probabilities. In the first, the success probabilities given fast and slow are $1/2-\theta/2$ and $1/2+\theta$ respectively, with $|\theta|<1/2$. In the second, exchange these two functions. Keep $x$ fixed.

The logs at $\theta=0$ have identical distributions, even if they include the discarded actions. Both policies have single-draw success derivative $+1/4$. Let $c=(3+2\sqrt3)/4$, the [group multiplier](math.md) at $k=4,q=1/2$. A preselected ticket has fast probability $1/2$, while the fast share in a race averages $221/256$.

| Fast slope | Slow slope | Preselect | Race |
|---:|---:|---:|---:|
| $-1/2$ | $+1$ | $c/4$ | $-151c/512$ |
| $+1$ | $-1/2$ | $c/4$ | $+407c/512$ |

The signs differ because the two policies assign different log-probability derivatives to the same outcomes. Any test using only the distribution of observed lengths and rewards at this policy must have the same output distribution in both worlds. Under equal prior odds a binary decision about whether the sign flips has error $1/2$. Scores, access to the policy's parameterization or experiments at perturbed weights can supply the missing information. This restriction is why we separate the [public bank replay](measurements.md) from the trained-model and frozen-score experiments.

## The expected Race field

Write $g=(g_x,g_q,g_d)$ for the expected raw score update in these coordinates. Let $N\sim\mathrm{Bin}(n,x)$, $M=\min(N,k)$ and $a(x)=\mathbb E[M]/k$. Let $W_i$ be the standardized weight including the $1/k$ factor from [the target](math.md), and write

$$
c(q)=\frac{\mathbb E\sqrt{J(k-J)}}{kq(1-q)},\qquad J\sim\mathrm{Bin}(k,q).
$$

Condition on the retained durations at $d=0$. The rewards $R_i$ are still i.i.d. Each weight has zero mean by exchangeability and the fact that the weights sum to zero. The score for $q$ is $(R_i-q)/(q(1-q))$ and the score for $d$ equals this times the fast indicator. The score for $x$ depends only on duration. Hence on this surface

$$
g=(0,c(q),c(q)a(x)).
$$

Preselect replaces $a(x)$ by $x$. Along any scalar policy through this surface with conditional success slopes $f$ and $s$, the expected Race component is $c(q)[a(x)f+(1-a(x))s]$. This proves the calculation above. Whenever $n>k$ and $0<x<1$, $a(x)>x$. Choosing $f=\tau-1$ and $s=\tau$ with $x<\tau<a(x)$ gives opposite signs at **every** oversubscription ratio.

## No positive scalar can generally turn this field into a gradient

**Claim.** For any $n>k\ge2$ and any interior point with $d=0$, there is no neighborhood on which $h g=\nabla V$ for a positive continuously differentiable scalar $h$ and a scalar objective $V$.

**Proof.** Let $X\sim\mathrm{Bin}(n-1,x)$. Differentiating the expected capped count by changing the fast probability of one ticket at a time gives

$$
\partial_x g_d=c(q)\frac{n}{k}\Pr(X\le k-1).
$$

To find $\partial_d g_x$, let $S$ denote the retained fast indices. The sample component in $x$ equals $\sum_{i\in S}W_i/[x(1-x)]$ because the weights sum to zero. Holding the durations fixed, differentiate the distribution of the retained marks. Unretained marks integrate to one. At $d=0$,

$$
\frac{\mathbb E[W_i(R_j-q)]}{q(1-q)}
=\begin{cases}
c(q)/k & i=j,\\
-c(q)/(k(k-1)) & i\ne j.
\end{cases}
$$

The diagonal follows from the formula for the ordinary update. The off-diagonal follows by summing over $i$ and using exchangeability. Summing over $i,j\in S$ gives

$$
\partial_d g_x=\frac{c(q)\mathbb E[M(k-M)]}{k(k-1)x(1-x)}.
$$

Subtracting yields the strictly positive gap

$$
\partial_x g_d-\partial_d g_x=
c(q)\frac{n(n-k)}{k(k-1)}\,\frac{x}{1-x}\Pr(X\le k-2).
$$

To check the last step, use $\mathbb E[M(k-M)]=nx\mathbb E[(k-1-X)_+]$. After factoring out $c(q)n/[k(k-1)]$, raise the degree of the second binomial sum by multiplying by $1=x+(1-x)$. For $1\le j\le k-1$ the coefficient of $x^j(1-x)^{n-1-j}$ in the difference is
$j\binom{n-1}{j}-(k-j)\binom{n-1}{j-1}=(n-k)\binom{n-1}{j-1}$.
The constant-index term cancels.

Now symmetry of the $x,q$ mixed partials of $V$ forces $c(q)\partial_x h=0$, because $g_x=0$ and $g_q=c(q)$ everywhere on $d=0$. Thus $\partial_x h=0$. Symmetry in $x,d$ would then require $h(\partial_x g_d-\partial_d g_x)=0$, a contradiction. The argument includes the constant factor $h=1$.

This proof concerns a single scalar objective for the **expected** field on an open set. Each frozen batch can still define its own surrogate loss. The proof allows any smooth local change of policy coordinates by the chain rule. It does not rule out progress on some metric, a matrix preconditioner, or a potential on a restricted one-dimensional parameter path. For $n=k$ the gap vanishes and the ordinary update has potential $\int^{q+xd} c(u)\,du$.

[Nota and Thomas](https://arxiv.org/abs/1906.07073) asked the related question for policy gradients with an omitted time discount. Here there is a single decision, no discount and no policy lag. The selection of members within a group creates the obstruction.
