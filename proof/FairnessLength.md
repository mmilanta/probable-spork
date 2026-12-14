# Fairness and match length

How much can a scoring rule amplify a small advantage on each point? Suppose Player 1 wins each point independently with probability $p$. Write $q(p)$ for their chance of winning the match.

Let $\tau$ be the number of points played. **Assume only that the expected match length at equal strength is finite**, $\mathbb E_{1/2}[\tau]<\infty$. Then $q$ is differentiable at $1/2$ and

$$
\boxed{\left[q'\left(\tfrac12\right)\right]^2 \le \mathbb E_{1/2}[\tau].}
$$

For example, doubling a small advantage requires **at least four points on average**. Playing until either player leads by two points achieves this minimum.

The labels below follow the [Lean definitions](FairnessLength.lean) in order. The [proof in words](proof.md) explains why the final point lead controls the slope.

## Scoring and finished histories

**Match result** · `Outcome`

Write $W$ for a match win and $L$ for a match loss, both from Player 1’s perspective.

**Point history** · `History`

Record each point as $+1$ if Player 1 wins it and $-1$ if Player 2 wins it. These correspond to `true` and `false` in Lean. A history is a finite sequence $h=(b_1,\ldots,b_n)$ of these points, in order. Its length is $|h|=n$.

**Scoring rule** · `Game`

A game $G=(s_0,T)$ starts in state $s_0$. Given the current state $s$ and the next point $b$, the rule $T(s,b)$ returns either a new state or a match result. If $S$ is the set of scoring states, then

$$
s_0\in S,
\qquad
T:S\times\{-1,+1\}\longrightarrow S\sqcup\{W,L\}.
$$

**Finished histories** · `finish`

A **finished history** starts at $s_0$ and stops exactly when the scoring rule declares a winner. Write $H_W$ for the histories ending in a win and $H_L$ for those ending in a loss. Together they form the set $H=H_W\cup H_L$ of all finished histories.

Suppose the first player to lead by two points wins. For the sequence $(+1,-1,+1,+1)$, Player 1’s lead follows $0\to1\to0\to1\to2$. The fourth point decides the match, so this history belongs to $H_W$.

## Probabilities and mean length

**Probability of one sequence** · `historyWeight`

If Player 1 wins $u$ points and loses $v$ in a particular history $h$, its probability is

$$
w_p(h)=p^u(1-p)^v.
$$

For the winning history above, $w_p(h)=p^3(1-p)$. At equal strength every history of length $n$ has weight $2^{-n}$, so this one has weight $1/16$.

**Probability of a result** · `outcomeProbability`

Sum over the histories that end with the chosen result $o$.

$$
P_o(p)=\sum_{h\in H_o}w_p(h),
\qquad o\in\{W,L\}.
$$

**Match-win probability** · `winProbability`

Player 1 wins the match with probability $q(p)=P_W(p)$.

**Mean match length** · `HasFiniteMeanAtFair`, `expectedLengthAtFair`

Imagine two equally strong players playing the same format many times. The average number of points per match estimates

$$
\mathbb E_{1/2}[\tau].
$$

A match that never ends has $\tau=\infty$. Thus $\mathbb E_{1/2}[\tau]<\infty$ implies that the match ends with probability one.

## Fairness and the bound

**Fairness** · `HasFairness`

The game has fairness $F$ if the following limit exists and equals $F$.

$$
F=q'\left(\tfrac12\right)
 =\lim_{\varepsilon\to 0}
  \frac{q(\tfrac12+\varepsilon)-q(\tfrac12)}{\varepsilon}.
$$

For example, when $F=2$, a small increase in point-win probability produces about twice that increase in match-win probability.

**Fairness–length inequality** · `FairnessLengthBound`

If $\mathbb E_{1/2}[\tau]<\infty$, then fairness $F$ exists and

$$
\boxed{F^2\le \mathbb E_{1/2}[\tau].}
$$

## The Δ match

**First to lead by $d$** · `deltaGame`

The state is Player 1’s lead $s\in\mathbb Z$, initially zero. After point $b$, the new lead is $s'=s+b$. For a positive integer $d$, the scoring rule is

$$
T_d(s,b)=
\begin{cases}
W & s'=d,\\
L & s'=-d,\\
s' & \text{otherwise}.
\end{cases}
$$

**Equality** · `DeltaSharpness`

For every positive integer $d$, the Δ match is balanced, meaning $q(1/2)=1/2$. Its fairness and mean length at equal strength are

$$
F=d,\qquad \mathbb E_{1/2}[\tau]=d^2.
$$

In particular, the two-point lead rule has $F=2$ and $\mathbb E_{1/2}[\tau]=4$. Each match ends with a lead of exactly two, even though it can take arbitrarily many points to get there.
