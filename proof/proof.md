# The fairness–length inequality

**Marco Milanta**

A scoring rule can turn a small edge on each point into a much bigger edge in the match. How large can that effect be? It depends on how closely the match winner tracks the final lead in points.

## The setup

Player 1 wins each point independently with probability $p$. After each point, the scoring rule decides whether to play on or declare a winner. A game graph does this by following the edge for the point winner and stopping when it reaches a win or loss state.

Let $q(p)$ be the probability that the rule eventually declares Player 1 the winner. Let $\tau$ count the points played, with $\tau=\infty$ if play continues forever.

**Assume $\mathbb E_{1/2}[\tau]<\infty$.** This implies that the match ends almost surely at equal strength. We will prove that $q$ is differentiable at $1/2$ and that its slope, the fairness $\mathcal F=q'(1/2)$, satisfies

$$
\boxed{\mathcal F^2\leq \mathbb E_{1/2}[\tau].}
$$

For a small point advantage $\varepsilon$, the match-win probability is therefore $q(1/2)+\mathcal F\varepsilon+o(\varepsilon)$.

## The final point lead

Write $B_i=+1$ if Player 1 wins point $i$ and $B_i=-1$ otherwise. For a finished match, set

$$
S_\tau=B_1+\cdots+B_\tau,
\qquad
Y=\begin{cases}
+1 & \text{if Player 1 wins the match},\\
-1 & \text{if Player 1 loses the match}.
\end{cases}
$$

The two facts we need are

$$
\mathcal F=\mathbb E_{1/2}[Y S_\tau],
\qquad
\mathbb E_{1/2}[S_\tau^2]=\mathbb E_{1/2}[\tau].
$$

The first says that the slope is large when the winner tends to finish far ahead in points. The second says how much point lead a match of a given average length can produce.

### Each fair point adds one to the expected squared lead

Imagine generating an infinite sequence of points and reading it only until the scoring rule stops. At every point the rule chooses to play, the next result is still a fair coin. If the current lead is $s$, the next lead has mean $s$ and expected square

$$
\frac{(s+1)^2+(s-1)^2}{2}=s^2+1.
$$

If the match has ended, the lead stays where it is. Write $\tau_n=\min(\tau,n)$ for the number of points played by time $n$. Adding the expected changes from the initial lead of zero gives

$$
\mathbb E_{1/2}[S_{\tau_n}]=0,\qquad
\mathbb E_{1/2}[S_{\tau_n}^2]=\mathbb E_{1/2}[\tau_n].
\tag{1}
$$

For any single match, the stopped lead $S_{\tau_n}$ equals $S_\tau$ as soon as $n$ reaches the end of the match. The difficulty is that a different match might last much longer. Even a rare long match could contribute a large squared lead to the average.

We will bound the mean squared change in the lead by the expected number of points still to play. For example, if $n=5$ and the match lasts seven points, the remaining change is $B_6+B_7$. Its square can be four even though only two points remain. The bound holds after averaging over matches.

**Step 1. Count only the points played after $n$.**

Imagine starting a second counter at zero after point $n$. The official score continues as before. For $i\ge n$, the new counter reads $D_i=S_{\tau_i}-S_{\tau_n}$. If the match ended by point $n$, this counter stays at zero.

Suppose the counter reads $x$ just before point $i>n$. If the match is still going, its square changes by $(x+1)^2-x^2$ or $(x-1)^2-x^2$, each with probability $\tfrac12$. The average change is one. If the match has ended, the change is zero. Thus

$$
  \mathbb E_{1/2}[D_i^2-D_{i-1}^2]
   =\mathbb P_{1/2}(\tau\ge i)
   =\mathbb E_{1/2}[\tau_i-\tau_{i-1}].
$$

The last equality holds because $\tau_i-\tau_{i-1}$ is one exactly when point $i$ is played. For $k>n$, sum from $i=n+1$ to $k$. The intermediate terms cancel on both sides and $D_n=0$, so

$$
  \mathbb E_{1/2}\big[(S_{\tau_k}-S_{\tau_n})^2\big]
  =\mathbb E_{1/2}[\tau_k-\tau_n]
  \le \mathbb E_{1/2}[\tau-\tau_n].
\tag{2}
$$

**Step 2. Let $k$ grow while keeping $n$ fixed.**

On every match that finishes by point $k$, the counter has reached its final value $S_\tau-S_{\tau_n}$. Keeping just those matches in the left side of (2) can only decrease the expectation, because every squared change is nonnegative. Hence

$$
  \mathbb E_{1/2}\big[(S_\tau-S_{\tau_n})^2\,\mathbf 1_{\{\tau\le k\}}\big]
  \le \mathbb E_{1/2}[\tau-\tau_n].
$$

For a match lasting $t$ points, the indicator is zero for $k<t$ and one for $k\ge t$. Thus the quantity inside the expectation increases from zero to $(S_\tau-S_{\tau_n})^2$. Since the match ends almost surely, monotone convergence gives

$$
  0\le \mathbb E_{1/2}\big[(S_\tau-S_{\tau_n})^2\big]
  \le \mathbb E_{1/2}[\tau-\tau_n].
$$

**Step 3. Let $n$ grow.**

The right side is the expected number of points left after point $n$. Since $\tau_n$ increases to $\tau$, monotone convergence gives $\mathbb E_{1/2}[\tau_n]\to\mathbb E_{1/2}[\tau]$. Finiteness of the limit justifies subtracting the two expectations, giving

$$
  \mathbb E_{1/2}[\tau-\tau_n]
  =\mathbb E_{1/2}[\tau]-\mathbb E_{1/2}[\tau_n]\longrightarrow 0.
$$

Thus the mean squared difference between the final lead and the lead at the cutoff tends to zero. This is precisely convergence in mean square.

**Step 4. Recover the mean and the second moment.**

Write $Z_n=S_\tau-S_{\tau_n}$ for the remaining change. By (1) and Cauchy--Schwarz,

$$
  \big|\mathbb E_{1/2}[S_\tau]\big|=\big|\mathbb E_{1/2}[Z_n]\big|
  \le \sqrt{\mathbb E_{1/2}[Z_n^2]}\longrightarrow 0.
$$

For the second moment, expand $S_\tau=S_{\tau_n}+Z_n$ and use (1) again to get

$$
  \mathbb E_{1/2}[S_\tau^2]
  =\mathbb E_{1/2}[\tau_n]+2\mathbb E_{1/2}[S_{\tau_n}Z_n]+\mathbb E_{1/2}[Z_n^2].
$$

The last term tends to zero by Step 3. The middle term also vanishes, since Cauchy--Schwarz gives

$$
  \big|\mathbb E_{1/2}[S_{\tau_n}Z_n]\big|
  \le \sqrt{\mathbb E_{1/2}[\tau_n]\,\mathbb E_{1/2}[Z_n^2]}
  \le \sqrt{\mathbb E_{1/2}[\tau]\,\mathbb E_{1/2}[Z_n^2]}\longrightarrow 0.
$$

Only the first term remains in the limit. We conclude that $\mathbb E_{1/2}[S_\tau]=0$ and $\mathbb E_{1/2}[S_\tau^2]=\mathbb E_{1/2}[\tau]$.

### How much does one point matter?

Suppose that winning the next point would give Player 1 an $80\%$ chance of winning the match, while losing it would leave a $30\%$ chance. Raising the chance of winning this point alone from $50\%$ to $51\%$ raises the chance of winning the match from $55\%$ to $55.5\%$. Exactly half of the advantage carries over, because $0.80-0.30=0.50$.

What if Player 1 has that advantage on **every** point? We can measure its effect by taking it away one point at a time, starting with the first. That way, the score we reach before each change always comes from a match between equal players. This matters because $\mathbb E_{1/2}[\tau]<\infty$ is the only length assumption we have.

Write $V_p(s)$ for the probability of eventually winning the match from score $s$ when Player 1 wins each remaining point independently with probability $p$. At the start, $V_p(s_0)=q(p)$. At the end, the value is $1$ for a win and $0$ for a loss.

Let $s_+$ and $s_-$ be the scores after winning and losing the next point. The **importance** of that point is the difference

$$
\Delta_p(s)=V_p(s_+)-V_p(s_-).
$$

Write $X_i$ for the score after $i$ points, starting at $X_0=s_0$. Once the match ends, the score stays fixed and all further importances are zero.

**Step 1. Change just the next point.** Fix $p=1/2+\varepsilon$, allowing either sign of $\varepsilon$. If all remaining points are played at $p$, the chance of winning is

$$
V_p(s)=pV_p(s_+)+(1-p)V_p(s_-).
$$

If we make just the next point fair, the chance becomes

$$
\tfrac12 V_p(s_+)+\tfrac12 V_p(s_-).
$$

The difference is exactly $\varepsilon\Delta_p(s)$, as in the opening example.

**Step 2. Remove the advantage one point at a time.** Imagine playing the first $i$ points at equal strength and all remaining points at $p$. The chance of winning is $\mathbb E_{1/2}[V_p(X_i)]$. Extending the equal-strength part from $i-1$ points to $i$ changes only point $i$. By Step 1,

$$
\mathbb E_{1/2}[V_p(X_{i-1})]-\mathbb E_{1/2}[V_p(X_i)]
=\varepsilon\,\mathbb E_{1/2}[\Delta_p(X_{i-1})].
$$

Summing from $i=1$ to $n$ cancels the intermediate values. Since points after the end contribute zero, we have

$$
q(p)-\mathbb E_{1/2}[V_p(X_n)]
=\varepsilon\,\mathbb E_{1/2}\!\left[\sum_{i=1}^{\tau_n}\Delta_p(X_{i-1})\right].
$$

Almost every match between equal players ends. So $V_p(X_n)$ eventually equals $1$ for a win and $0$ for a loss. Its expectation tends to $q(1/2)$ because it stays in $[0,1]$. On the right, each importance has magnitude at most one, so the sum is bounded in absolute value by $\tau$. Dominated convergence gives the exact identity

$$
q(p)-q(1/2)
=\varepsilon\,\mathbb E_{1/2}\!\left[\sum_{i=1}^{\tau}\Delta_p(X_{i-1})\right].
$$

**Step 3. Let the advantage tend to zero.** Inside the expectation, only the values assigned to scores depend on $p$. The scores themselves come from a match played throughout at equal strength.

To see why the values vary continuously, start the same argument at any reachable score $s$. Write $\tau^{(s)}$ for the number of points needed to finish from there. Its mean at equal strength is finite. Indeed, some finite sequence reaches $s$ with positive probability, so an infinite mean from $s$ would force an infinite mean from the start. Applying the identity from $s$ and bounding each importance by one gives

$$
|V_p(s)-V_{1/2}(s)|\le |\varepsilon|\,\mathbb E_{1/2}[\tau^{(s)}].
$$

Thus $V_p(s)$ tends to $V_{1/2}(s)$. Applying this to both successor scores gives $\Delta_p(s)\to\Delta_{1/2}(s)$. Almost every match between equal players has only finitely many points, so the sum converges term by term along each such match. Its magnitude is still bounded by $\tau$. Dividing the identity by $\varepsilon\ne 0$ and applying dominated convergence gives

$$
\mathcal F
=\lim_{\varepsilon\to0}\frac{q(1/2+\varepsilon)-q(1/2)}{\varepsilon}
=\mathbb E_{1/2}\!\left[\sum_{i=1}^\tau\Delta_{1/2}(X_{i-1})\right].
$$

**Step 4. Connect importance to the winner’s margin.** The product $YB_i$ is $+1$ if the eventual match winner won point $i$ and $-1$ if the winner lost it. Its sum over all points is the winner’s margin $YS_\tau$.

At a nonterminal score $s$ just before point $i$, the two outcomes are equally likely. If Player 1 wins the point, the expected winner sign is $2V_{1/2}(s_+)-1$. If Player 1 loses it, the expected sign is $2V_{1/2}(s_-)-1$, and multiplying by $B_i=-1$ reverses that sign. Hence

$$
\begin{aligned}
\mathbb E_{1/2}[YB_i\mid X_{i-1}=s]
&=\tfrac12\big(2V_{1/2}(s_+)-1\big)-\tfrac12\big(2V_{1/2}(s_-)-1\big)\\
&=\Delta_{1/2}(s).
\end{aligned}
$$

Count both contributions as zero if point $i$ is never played. Both sums of absolute values are bounded by $\tau$, so we can average over scores and sum over points to get

$$
\mathcal F
=\mathbb E_{1/2}\!\left[\sum_{i=1}^\tau\Delta_{1/2}(X_{i-1})\right]
=\mathbb E_{1/2}\!\left[\sum_{i=1}^\tau YB_i\right]
=\mathbb E_{1/2}[Y S_\tau].
$$

### The bound and when it is sharp

Now Cauchy–Schwarz gives the result in one line. The winner sign always has square $1$, so

$$
\mathcal F^2
=\bigl(\mathbb E_{1/2}[Y S_\tau]\bigr)^2
\leq \mathbb E_{1/2}[Y^2]\,\mathbb E_{1/2}[S_\tau^2]
=\mathbb E_{1/2}[\tau].
$$

Equality holds precisely when the final lead is a fixed multiple of the winner sign, $S_\tau=cY$ almost surely. For positive fairness, that means the winner always finishes ahead by exactly the same number of points.

The [Δ match](../proby/examples/delta.py) makes this happen by stopping the first time either player leads by $d$ points, for a positive integer $d$, and awarding the match to that player. Symmetry gives balance and the final lead is $S_\tau=dY$. The rule has finite expected length because the lead stopped at $\tau\wedge n$ has magnitude at most $d$, so $\mathbb E_{1/2}[\tau\wedge n]=\mathbb E_{1/2}[S_{\tau\wedge n}^2]\leq d^2$ for every $n$. The two identities then give $\mathcal F=d$ and $\mathbb E_{1/2}[\tau]=d^2$.

## The sum of squared importances

For a balanced game, $q(1/2)=1/2$. Write $\Delta_i=\Delta_{1/2}(X_{i-1})$. At equal strength, the value of the current score is the average of its two successor values. So the win probability moves by $B_i\Delta_i/2$ on point $i$, and the conditional expectation of the winner sign moves by $B_i\Delta_i$.

These changes have mean zero given the previous points. When we square their sum through $n$ points and take expectations, the cross terms vanish. The conditional expectation starts at zero and eventually equals $Y$, so

$$
\mathbb E_{1/2}\!\left[\sum_{i=1}^{\tau_n}\Delta_i^2\right]
=\mathbb E_{1/2}\!\left[(2V_{1/2}(X_n)-1)^2\right]
\longrightarrow \mathbb E_{1/2}[Y^2]=1.
$$

The square on the right is bounded by one. The sum on the left increases to the sum over the whole match. Thus every balanced game has expected total squared importance one, while the expected total importance is its fairness.
