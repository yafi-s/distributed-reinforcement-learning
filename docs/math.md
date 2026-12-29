# Which update does a scheduler estimate?

The shortest way to reproduce the two examples on this page is `python -m hedge.demo`. It uses NumPy and the same coefficient code as the training loop. A [separate exact example](adam.md) shows why the mean identity stops before the adaptive optimizer.

## The target

Fix the current policy and one prompt. A logical ticket $i$ has action sequence $y_i$, binary reward $r_i$, score $s_i=\nabla_\theta \log \pi_\theta(y_i\mid x)$ and a completion time. Scores sum over actions, including a sampled stop. A population consists of $n$ potential tickets. They may have arbitrary relationships between scores, rewards and time.

For a size-$k$ group $S$, with $k\ge2$, let

$$
G(S)=\frac{1}{k}\sum_{i\in S}\frac{r_i-\bar r_S}{\sqrt{\bar r_S(1-\bar r_S)}}s_i.
$$

Set $G(S)=0$ when all rewards agree. This is the ascent direction for an on-policy score surrogate with the group advantages held constant. The implementation minimizes its negative. Define

$$
G_* = \binom{n}{k}^{-1}\sum_{|S|=k}G(S),\qquad F=G(H),
$$

with $H$ the first $k$ distinct completions after breaking ties. Our target is $G_*$ conditional on the potential population. A uniform planned group $U$ has this conditional expectation. With independent identically distributed tickets, its marginal law is that of an ordinary $k$-sample group.

For context, if the prompt has success probability $0<q<1$, the expected ordinary group update is a positive multiple of $\nabla q$. Given $m$ successes, the mean scores within the two classes are $\nabla q/q$ and $-\nabla q/(1-q)$ under the usual score-function identity for a fixed verifier. Substitution and averaging give

$$
\mathbb E[G(U)]=\frac{\mathbb E_{m\sim\mathrm{Bin}(k,q)}[\sqrt{m(k-m)}]}{kq(1-q)}\nabla q.
$$

This coefficient equals one for $k=2$. It can reweight different prompts for larger groups. The target does not cover clipping, KL penalties, stale actions, nonlinear optimizer transforms or the final model.

## A direction reversal with three actions

Let a one-step policy have logits $\theta(0,1,3)$, rewards $(1,0,1)$ and durations $(1,2,3)$ for actions A, B and C. At $\theta=0$ the actions are uniform. The scores are the features minus $4/3$. Keep two of four independent draws. Only two mixed pairs matter.

| Pair | Update | Probability under preselection | Probability under the race |
|---|---:|---:|---:|
| AB | $-1/2$ | $2/9$ | $28/81$ |
| BC | $+1$ | $2/9$ | $4/81$ |

The race returns AB exactly when one draw is A and at least one other is B. There are $4(2^3-1)$ such strings. BC requires one B and three Cs. Thus

$$
\mathbb E[G(U)] = 1/9,\qquad \mathbb E[F] = -10/81.
$$

The naive half-and-half mixture is still negative at $-1/162$. This is a marginal sign reversal over all 81 ordered pools. A nonzero discrepancy for one fixed pool, on its own, would be weaker evidence.

There is also a [four-action counterexample](field.md) where the entire reward count distribution is unchanged. It shows that the expected Race field can fail to equal a scalar gradient even after allowing local rescaling.

## Correcting the race

The preselected $U$ must be independent of the potential outcomes and the order that produces $H$. The continuation decision must not affect that order. Once the head is known, let $D=U\setminus H$ be the planned late identities. With independent probability $p>0$ continue those tickets to completion. Let $A$ denote this Bernoulli coin. No other late outcomes are required.

Conditional on $D$ and the fixed population and head, the early part of $U$ is uniform among size-$(k-|D|)$ subsets of $H$. Average it out.

$$
R(D) = \binom{k}{k-|D|}^{-1}
\sum_{B\subseteq H,\ |B|=k-|D|}G(B\cup D).
$$

Use the fast group as a control with a fixed scalar coefficient $b$.

$$
\widehat G=bF+\frac{A}{p}(R(D)-bF).
$$

When $A=0$ return $bF$ immediately. On the continuation branch the residual can require a negative coefficient on the fast update. Simply mixing a planned group and a fast group does not perform this correction.

**Conditional mean.** Average first over $A$ to obtain $R(D)$. Average then over $D$ to obtain $G_*$. A control and a positive probability selected from head information alone work by the same argument, provided the plan and coin obey these conditional independence assumptions. In particular, prioritizing planned slots before the race is decided can invalidate the conditioning argument. A dropped audit, hardware-dependent change to a ticket, or policy update during decoding can also break it.

**Variance.** Let $V=\mathbb E\lVert G(U)-G_*\rVert^2$, $D_v=\mathbb E\lVert R(D)-G_*\rVert^2$ and $C_b=\lVert G_*-bF\rVert^2$ under this conditioning. Independence and centering give

$$
\mathbb E\lVert\widehat G-G_*\rVert^2
= D_v/p + (1/p-1)C_b.
$$

For the paired estimator using $G(U)$ in place of $R(D)$, substitute $V$ for $D_v$. The integrated estimator is the conditional expectation of the paired one given $A,D$. The reduction in conditional covariance is positive semidefinite. Its trace is $(V-D_v)/p\ge0$. This comparison uses the same continuations and does not imply lower variance than ordinary preselection.

**Calibration.** Across a collection of banks, sum these moments. A constant $b$ minimizing $C_b$ is $\sum\langle F,G_*\rangle/\sum\lVert F\rVert^2$ when the denominator is positive. Use zero otherwise. For a nondegenerate collection the smallest constant continuation probability matching preselection error is

$$
p_{\min}=\frac{D_v+C_b}{V+C_b}.
$$

This is a descriptive design calculation for the observed banks. See the [held-out check](measurements.md). The main learning experiment fixes $p=b=1/2$ throughout.

## A sharp cost of missing the last ticket

Consider two possible populations. Everything the controller can observe before resolving a particular late ticket $j$ is identical. Other tickets have zero reward and zero score. Ticket $j$ succeeds and has score $+v$ or $-v$. This pair is realizable at zero logits with one fast action of feature zero and two equally slow terminal branches of opposite feature. Give both branches an identical prefix through the stopping point. Condition on $n-1$ fast responses and one slow one. The slow branch's sign is hidden until observation.

The census means in the two populations are $\pm m$ with $m=\sqrt{k-1}\,v/n$. Indeed $j$ enters $k/n$ of the subsets and has weight $\sqrt{k-1}/k$ when included. Suppose the probability of resolving $j$ is $\rho$ in both populations, with identical information on the non-observation event. No private random stream or side channel reveals the hidden answer. This is an observation model. A controller that can compute the missing answer by another route must count that computation as an observation.

If $\rho=0$, a statistic of the observations cannot be unbiased in both populations. Otherwise let $a$ be its common conditional mean when $j$ is missing. For an estimator unbiased in a population with mean $\mu$, its conditional mean on observation must be $(\mu-(1-\rho)a)/\rho$. By the variance of these two conditional means alone,

$$
\mathbb E\lVert\widehat G-\mu\rVert^2\ge
\frac{1-\rho}{\rho}\lVert\mu-a\rVert^2.
$$

At least one of $\lVert m-a\rVert^2$ and $\lVert -m-a\rVert^2$ is at least $\lVert m\rVert^2$. The worst-case lower bound on this pair is therefore $(1-\rho)\lVert m\rVert^2/\rho$. With $\rho=pk/n$, the audited estimator returns zero on non-observation and exactly $\pm m/\rho$ otherwise. It attains that bound on both populations. This sharpness is specific to the pair and the observation model.

## Computing the update without subset enumeration

When a size-$k$ group contains $m$ successes, each success has weight $\sqrt{(k-m)/m}/k$ and each failure has weight $-\sqrt{m/(k-m)}/k$ for $0<m<k$. Both weights are zero for a constant group. For an audit with $d$ late members, $z$ late successes and $h$ early successes, draw $X$ from a hypergeometric population of $k$ with $h$ successes and $k-d$ draws. The group contains $z+X$ successes. A specific early success is included with conditional probability $X/h$, and a specific early failure with probability $(k-d-X)/(k-h)$. A late member is always included. Absent classes contribute zero.

[The implementation](../hedge/estimator.py) tabulates these four coefficients by $(h,d,z)$. Counting rewards and applying the table is linear in group width after precomputation. Only the tests and diagnostics enumerate planned subsets. [The independent trace reader](../hedge/trace.py) checks the same coefficients by explicit enumeration.

## Time and work under an ideal launch

Let $L_i$ be response lengths and $T$ the $k$th order statistic. With simultaneous dispatch and equal token rate, preselection has expected barrier $B=\mathbb E_U\max_{i\in U}L_i$ and work $W=(k/n)\sum_i L_i$. A race spends $W_F=\sum_i\min(T,L_i)$ tokens. Every planned group has a maximum at least $T$. Consequently

$$
B_{\mathrm{audit}}=(1-p)T+pB,\qquad
W_{\mathrm{audit}}=W_F+p(k/n)\sum_i (L_i-T)_+.
$$

This schedule can shorten the wait while spending more tokens. The [fixed-worker benchmark](latency.md) measures a separate physical system in which candidates queue and cancellation takes time.
