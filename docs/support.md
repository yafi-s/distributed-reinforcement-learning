# Can a scheduler always skip one late answer?

**No, if it promises the exact four-subset target on every pool.** Even observing a random three out of four late tickets can make the goal impossible. The obstruction is small in the example below. It is about whether exact unbiasedness is possible, without a claim about practical error on typical prompts.

## Four hidden decisions

Hold the fast answers, all lengths and all visible prefixes fixed. For the four late answers take independent, fair signs $x_1,\ldots,x_4$. The first late answer fails with scalar score $x_1$. The other three have scores zero and rewards $(1+x_i)/2$. Every early answer fails with score zero. These are possible responses of a categorical policy at zero logits with features $-1,0,0,+1$ on the four terminal outcomes. The two nonzero features are failures. Of the zero features, one succeeds and one fails. A prefix can separate fast and slow tickets without carrying information about the hidden terminal choice. Observing or computing a hidden bit by any route counts as observing that ticket.

Write $g(x)$ for the [four-subset census](math.md) and $\chi_S(x)=\prod_{i\in S}x_i$. Multiplying by all four signs and averaging cancels every group that omits at least one late ticket. In the one surviving group the failure weight with $m$ successes is $u_m=-\sqrt{m/(4-m)}/4$ for $m=1,2,3$, with $u_0=0$. Thus the interaction coefficient is

$$
c=\mathbb E_x[g(x)x_1x_2x_3x_4]
=\frac{u_3-3u_2+3u_1-u_0}{8\cdot70}
=\frac{3/4-\sqrt{3}/2}{560}\ne0.
$$

If even one bit is missing, a function of the revealed bits has zero correlation with this product. The argument extends to a sequential search that always stops before seeing all four. Fix its internal randomness. Each terminal branch has left a bit unqueried. Flipping that bit keeps the branch and its output identical and flips the product. Sum over the branches, then over the algorithm's randomness. The required conditional expectations cannot hold on all 16 populations.

## A sharp calculation for independent reveal sets

Now require that the random set $M$ of revealed late IDs be independent of all four hidden bits. The set can have any distribution and the output can use additional randomness. For each subset $S$ let $\lambda_S=\Pr(S\subseteq M)$, and let $g_S=\mathbb E_x[g(x)\chi_S(x)]$. Products of different sets are orthogonal and all 16 have squared norm one. These functions form a basis.

Freeze the algorithm's tape, including $M$. The coefficient $Z_S$ of its output vanishes unless $S\subseteq M$. Unbiasedness at every input requires $\mathbb E[Z_S]=g_S$. If $\lambda_S=0$ and $g_S\ne0$, it is impossible. Otherwise the least second moment of $Z_S$ is $g_S^2/\lambda_S$ by conditioning on inclusion. Orthogonality gives the exact minimum over estimators with this information,

$$
\inf_Z\mathbb E_{x,M}\bigl[(Z-g(x))^2\bigr]
=\sum_{S:g_S\ne0}(\lambda_S^{-1}-1)g_S^2.
$$

An estimator summing $g_S\chi_S(x)/\lambda_S$ over observed subsets with nonzero coefficients attains the minimum. It needs the full target function across the possible hidden inputs. This makes it an oracle benchmark for this finite example. For vector outputs the proof applies to each coordinate.

If each late ticket has inclusion probability $r$, then every nonempty subset has $\lambda_S\le r$. The all-or-none lottery attains equality for every subset at once. Its oracle returns the prior mean plus the difference from that mean divided by $r$ when everything is revealed. At $r=1/4$ this achieves $3\operatorname{Var}_x(g(x))$. Our **trained** Lottery arm uses half the fast gradient as its control, which need not be the prior mean. Real late outcomes need not be independent under the available information. The result supplies a reason to compare the policies, without predicting their learning curves.

## Independently check the calculation

Run the following after installing the test dependencies.

~~~sh
python -m hedge.support
python -m pytest tests/test_support.py
~~~

The [calculation](../hedge/support.py) averages over all 70 groups in each of the 16 populations. At a mean of one late observation, the oracle risks are 0.01107912 for the audit reveal distribution and 0.00778888 for the lottery. The [tests](../tests/test_support.py) construct an independent optimization problem with one unknown output for every possible observation. They solve for its minimum weighted norm and compare it with the formula. A second test removes the fourth-order term, then verifies that a random three suffice for the modified target.
