# Matching the gradient can reverse the first AdamW step

For a concrete counterexample, keep the **same** group size, launch width, prompt batch size, audit probability, control coefficient, AdamW epsilon and zero weight decay as in the [main study](protocol.md). This is a mathematical example chosen to test an inference. Its action probabilities were chosen after numerical exploration. It estimates no frequency of occurrence in the trained models.

## One scalar parameter

There are three actions A, B and C, with durations 1, 2 and 3, rewards 1, 0 and 1, and features $f=(0,1,2)$. Add $\theta f$ to base logits $\log(333,333,334)$. At $\theta=0$ the probabilities are $(.333,.333,.334)$. The success probability $q$ is increasing locally, since

$$
q'(0)=p_B(p_C-p_A)=0.000333 > 0.
$$

A prompt draws eight independent actions and keeps four. An update uses 16 independent copies of this prompt. Preselect uses its four planned answers. Race takes the fastest four. Each prompt in Audit uses a separate fair coin and half the fast update as its control. All methods use the same four-answer standardization. The [mean calculation](math.md) makes the expected raw gradients of Preselect, Paired and Audit identical.

On the first optimizer step with zero initial moments, bias correction removes the two moment-decay factors. If $g$ is the batch-mean **ascent** estimate, the parameter displacement divided by learning rate is

$$
\phi(g)=\frac{g}{|g|+10^{-8}}.
$$

It depends mostly on the sign. A rule with frequent small negative updates and rarer large positive updates can have positive expected $g$ and negative expected $\phi(g)$. This example does exactly that for Audit, even with batch size 16.

| Sampling rule | Expected raw gradient | Expected first step divided by learning rate |
|---|---:|---:|
| Preselect | +0.00054245 | +0.00613499 |
| Race | −0.28452344 | −0.99999044 |
| Paired | +0.00054245 | −0.02392050 |
| Audit | +0.00054245 | −0.00769202 |

The [Adam convergence counterexample](https://arxiv.org/abs/1904.09237) and [sign compression results](https://arxiv.org/abs/1901.09847) establish broader concerns about nonlinear gradient processing. Here the specific example comes from changing which responses the scheduler waits for.

## An integer certificate

Each mixed four-subset has m successes. In the score sum the common feature mean cancels. The only failure feature is one. Write D for the number of Cs minus the number of As in this subset. Its update is

$$
G=\frac{D}{4}\sqrt{\frac{4-m}{m}}\quad (0<m<4).
$$

The possible factors multiplying D are $\sqrt 3/4$, $1/4$ and $\sqrt 3/12$. With $m=0$ or $4$ the update vanishes. Represent each update by integers $(u,v)$ for the number $(u+v\sqrt 3)/144$. In this basis those three cases contribute $(0,36D)$, $(36D,0)$ and $(0,12D)$. The common denominator covers all compatible early-subset averages, whose divisors are 1, 4 or 6, and the factor of one half on the fast term.

1. Collapse the $3^8$ ordered populations into the 45 possible count triples $(a,b,c)$, using their multinomial multiplicity. All ties are between identical outcomes and features. Permuting physical identities has no effect after summing over the 70 uniform plans.
2. For each triple compute the pair of integers for each plan. Average pairs within strata indexed by the late members. Enumerate both coins. Each resulting event contributes $\binom{8}{a,b,c} 333^{a+b}334^c$ integer units of mass, out of $M=140\cdot 1000^8$. Add the weights of coincident atoms.
3. Sum sixteen prompt gradients by repeated discrete convolution on the integer pairs. The weights sum to $M^{16}$ exactly. Divide the resulting gradient by the batch size before applying the scalar optimizer.
4. Enclose $\sqrt 3$ by $\lfloor\sqrt{3\cdot 10^{36}}\rfloor/10^{18}$ and the next multiple of $10^{-18}$. For each gradient use the two endpoints in the correct order for the sign of v. The function $\phi$ is monotone. Round its two endpoint values outwards to integer multiples of $10^{-10}$, sum with exact multiplicities and round outwards again. The [saved integer bounds](../evidence/optimizer.json) certify the two opposite signs. No Monte Carlo error enters this calculation.

The [proof program](../hedge/optimizer_example.py) uses only the Python standard library. The [test](../tests/test_optimizer_example.py) separately compares every one-prompt atom with the general learner. For two prompts it checks the enclosure with 80-digit Decimal arithmetic and the result with actual PyTorch AdamW steps in float64.

~~~sh
python -m hedge.optimizer_example --check evidence/optimizer.json
~~~

This conclusion is about the expected parameter displacement starting from a fresh optimizer. It does not imply a sign for the expected change in a nonlinear test score or for a later update with accumulated state. It does show why a statistical correction needs a training experiment.
