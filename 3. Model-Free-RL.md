# Model-Free RL｜不知道环境模型，怎样直接从经验中学习？

上一篇，我们连一顿午饭都没吃，就算出了从今天开始一直去 B 的价值是 85。能这么做，靠的是老板事先把加菜的规则告诉了我们。

现在把那张表收起来。你只记得昨天没去 B，今天去 B 得了 4 分，第二天再去得了 9 分。第三天会怎样？没试过，老板也没说。

你当然可以先统计老板多大概率加菜，再照上一篇的办法做规划。这条路我们留到后面。今天先试试**跳过建立环境模型这一步，直接用吃过的这两顿饭改进以后的选择。**

假设仍用 $S$ 表示昨天没去 B，$F$ 表示昨天去了 B。我们手里的记录只有

$$
S\xrightarrow{B,\ 4}F\xrightarrow{B,\ 9}F.
$$

看到第一笔 4 分，你会想弄清楚去 B 到底值多少，还是想直接调整明天去 B 的概率？如果两件事都做，第一件事的结果又该怎么帮到第二件事？

下面三条路线可以分别展开。沿用上一篇的记号，$r$ 是刚收到的奖励，$s'$ 是下一状态，$\gamma=0.9$。到达真正的终点后，未来价值记作 0。为了便于比较，我们按**最后怎样得到策略**来分组。第三条也直接优化策略，所以它和第二条有交集。

<details>
<summary><strong>一、Value-Based RL｜先估计价值，再选动作</strong></summary>

## 1. 只吃了两顿，能不能评价第一顿？

先别急着找最好的餐厅。假设我们已经有了一套选择餐厅的办法 $\pi$，现在只想知道它表现如何。这就是上一篇的 Policy Evaluation。以前我们能把老板可能给出的结果全列出来，现在每次只能看到其中一个。

先把问题改成一次两天的短途旅行，第二顿之后就回家。若两天分别得了 4 分和 9 分，第一天开始的实际回报就是

$$
G_0=4+0.9\times9=12.1.
$$

多来几次这样的旅行，每次从同一个状态出发，按照同一套策略吃到最后，把回报平均起来，就能估计 $V^\pi(S)$。这叫 **Monte Carlo（MC）**。

还记得老虎机里那条红色公式吗？把一次拉杆的奖励换成从这一天到旅程结束的整段回报，就得到了

$$
V(S_t)\leftarrow V(S_t)+\alpha\bigl[G_t-V(S_t)\bigr].
$$

同一个状态第 $n$ 次计入统计时取 $\alpha=1/n$，就是样本平均。若想评价“今天先去 B”这个选择，只要改为统计从 $(S,B)$ 开始的回报，就得到了 $Q^\pi(S,B)$ 的估计。

<details>
<summary>同一趟旅行反复到达 F，应该统计几次？</summary>

假设连续三天吃 B，得到 $4,9,9$，第三天之后结束。第二天和第三天早上都处在 $F$，对应回报分别是 $9+0.9\times9=17.1$ 和 $9$。

- First-Visit MC 每一幕只记录第一次到达 $F$ 后的回报，这次记 17.1。
- Every-Visit MC 每次到达都记录，这次记 17.1 和 9。它们来自同一条轨迹，不能当成两次独立试验。

这个小例子只用来说明怎样记账。如果要区分“还剩两天”和“还剩一天”的价值，需要把剩余时间也放进状态。若这样做，这两个时刻就属于不同状态。

实际实现时，从终点向前递推 $G_t=R_{t+1}+\gamma G_{t+1}$，一次倒序遍历就能算出所有回报。First-Visit 要检查的是正序中有没有更早的访问。

</details>

### 如果这只是学期的第二天呢？

回到每天都要吃饭的情形。经历还是开头那两顿，可现在第二顿后面还有很长的未来。直接拿 12.1 当作全部回报，就等于把剩下的日子都算成了零。

有个办法。今天先把真正吃到的 4 分记下来，至于明天以后的账，暂时借用手头对 $F$ 的估计。假设之前估计 $V(S)=50$、$V(F)=60$，那么今天得到的新目标是 $4+0.9\times60=58$。取步长 0.1，新的 $V(S)$ 就是 $50+0.1(58-50)=50.8$。

$$
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t),
\qquad V(S_t)\leftarrow V(S_t)+\alpha\delta_t.
$$

这就是 **Temporal Difference Learning，TD(0)**。$\delta_t$ 叫 TD Error。借用已有估计构造新目标，叫作 Bootstrapping。第二天吃到 9 分以后，又能用 $9+0.9\times60=63$ 把 $V(F)$ 从 60 调到 60.3。下一次再从 $S$ 走到 $F$，这个改进就有机会传回 $S$。

| 方法 | 一次更新用什么？ | 用了环境模型？ | 借用了已有价值？ |
|---|---|---|---|
| DP | 所有可能后继的加权平均 | 是 | 是 |
| MC | 一条经历走到最后的真实回报 | 否 | 否 |
| TD(0) | 一次真实奖励加下一状态的估计 | 否 | 是 |

MC 要等，但不会把当前的价值估计误差带入完整回报。TD 可以边走边学，通常少受遥远随机事件的干扰，却可能被错误的下一状态估计带偏。这就是这里的 Bias–Variance Trade-off。两者谁学得快，取决于环境和数据。

<details>
<summary>同一批经历反复学，为什么 MC 和 TD 可能算出不同答案？</summary>

取 $\gamma=1$。只有一次从 X 出发，先得 0 到 Y，再得 0 结束。另外七次都直接从 Y 出发，其中六次得 1，一次得 0。

MC 看见 X 的那一次总回报就是 0，所以对 X 估计为 0。TD 看见 X 一定走到 Y，而 Y 的八次记录平均得 $6/8$，所以对 X 估计为 $0.75$。

批量表格 MC 拟合各状态实际观察到的回报，最小化样本平方误差。批量表格 TD(0) 在相应收敛条件下，相当于用这批数据的经验转移概率和平均奖励解 Bellman 方程，这叫 Certainty Equivalence。它能复用从别处到达 Y 后的经验，尽管算法没有显式建表学习转移模型。

</details>

### 等一步和等到最后之间，有没有折中？

有。先看 $n$ 步真实奖励，剩下的用估计补齐，就是 **n-step TD**。

$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^jR_{t+j+1}
+\gamma^n V(S_{t+n}).
$$

开头两顿都吃完，若此时还没结束，用同一张旧表计算，两步目标就是 $4+0.9\times9+0.9^2\times60=60.7$。只有真的结束了，尾部那一项才消失。

如果不想只押一个 $n$，还可以混合不同长度的目标。**TD($\lambda$)** 用 $\lambda$ 决定更信任多远的真实经历。$\lambda=0$ 只看一步，$\lambda$ 越接近 1，越重视更长的回报。

<details>
<summary>展开公式 · λ-return 的权重为什么能加到 1？</summary>

设这幕到时刻 $T$ 结束，$m=T-t$。前向视角的目标为

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{m-1}\lambda^{n-1}G_t^{(n)}
+\lambda^{m-1}G_t.
$$

前面各项权重相加为 $1-\lambda^{m-1}$，剩余的质量全给完整回报。因此有限幕里 $\lambda=1$ 恢复 MC。无限持续任务在 $\lambda<1$ 时使用相应无穷加权和。

后向视角可以给最近访问过的状态留下一条逐渐衰减的资格迹。例如表格型累积迹从零开始，

$$
e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbf 1\{S_t=s\},
\qquad V(s)\leftarrow V(s)+\alpha\delta_t e_t(s).
$$

这样后面出现的误差能同时修正此前多个状态。经典前向与后向写法在冻结估计、整幕后汇总更新时对应，在线逐步改参数时需区分具体版本。

</details>

## 2. 会评价以后，怎样改进策略？

假设有人直接告诉你 $V(S)=60$，$V(F)=90$，却没告诉你 A 和 B 各自把你送到哪里。光凭这两个数，你能决定今天去哪家吗？

上一篇可以，因为知道 $r$ 和 $P$，能向前算一步。现在要绕开这一步，最直接的办法就是把动作也记在表里。只要学会 $Q(s,A)$ 和 $Q(s,B)$，比较两个数就能选。

这就把上一篇的广义策略迭代搬了过来。按当前策略收集经验，更新 $Q$，再让价值较高的动作更容易被选中。**MC Control** 用完整回报更新，**TD Control** 则在每走一步后就能改。两者都得面对老虎机里的老问题，你总得给暂时被低估的动作一些机会。

<details>
<summary>展开看 · Exploring Starts、ε-greedy 和 GLIE 分别解决什么？</summary>

Exploring Starts 假设每个状态与动作组合都有正概率成为一幕的起点，真实任务往往做不到。更实用的办法是沿途探索。若贪心动作唯一，$\varepsilon$-greedy 给它 $1-\varepsilon+\varepsilon/|\mathcal A|$ 的概率，其余每个动作得到 $\varepsilon/|\mathcal A|$。

GLIE 同时要求每个相关状态动作对都被访问无穷多次，策略又在极限下对当前价值贪心。只让 $\varepsilon$ 下降不能保证第一条，尤其是需要连续探索多步才能到达的状态。

在有限表格、适当的奖励和任务条件下，SARSA 的经典收敛结果还要求每个状态动作对的步长满足 $\sum_n\alpha_n=\infty$、$\sum_n\alpha_n^2<\infty$。这类条件不能直接搬给神经网络。

</details>

### SARSA 和 Q-learning，明天那顿饭听谁的？

假设今天从 $S$ 去 B，拿到 4 分，到了 $F$。当前估计 $Q(F,A)=60$，$Q(F,B)=90$。明明 B 更好，可我们为了探索，明天实际选了 A。那今天这一步该朝哪个数字更新？

| 算法 | 拿什么代表明天？ | 本次目标 |
|---|---|---:|
| SARSA | 实际选出的 A | $4+0.9\times60=58$ |
| Expected SARSA | 按策略求平均，假设 A 占 10%，B 占 90% | $4+0.9\times87=82.3$ |
| Q-learning | 当前估计最高的 B | $4+0.9\times90=85$ |

它们都用 $Q(s,a)\leftarrow Q(s,a)+\alpha[Y-Q(s,a)]$，差别集中在 $Y$。

$$
\begin{aligned}
Y_{\text{SARSA}}&=r+\gamma Q(s',a'),\\
Y_{\text{Expected}}&=r+\gamma\sum_b\pi(b\mid s')Q(s',b),\\
Y_{\text{Q-learning}}&=r+\gamma\max_b Q(s',b).
\end{aligned}
$$

SARSA 的名字来自它用到的五个量 $S,A,R,S',A'$。当下一动作也从正在执行的策略中抽取，它把“以后还会偶尔探索”考虑了进去。Q-learning 可以一边探索，一边学习以后按贪心方式决策的价值。

想象一条贴着悬崖的近路。假如以后走每一步都可能随机偏一下，绕远路可能更划算；假如以后每一步都准确走最好的方向，贴边反而最快。这就是 Cliff Walking 中两种目标可能偏好不同路线的原因。

<details>
<summary>展开看 · n-step SARSA 和 SARSA(λ) 怎样接上前面的预测方法？</summary>

把 n 步目标末尾的 $V$ 换成实际选出的下一动作价值，

$$
G_{t:t+n}=\sum_{j=0}^{n-1}\gamma^jR_{t+j+1}+\gamma^n Q(S_{t+n},A_{t+n}).
$$

若提前终止，累加到终点并去掉尾项。再用前面 $\lambda$ 的权重混合这些目标，就是 SARSA($\lambda$) 的前向思路。这里的中间动作来自同一个行为策略。换策略复用多步数据时，中间动作的分布就值得重新检查了。

</details>

## 3. 用别人的经验，为什么有时要修正概率，有时不用？

实际生成数据的策略叫 Behavior Policy，记作 $b$；我们想评价或改进的策略叫 Target Policy，记作 $\pi$。两者相同是 On-policy，不同是 Off-policy。

假设我想知道“以后每天都吃 B”能拿多少分，你却给我一批每天随机选餐厅的记录。如果把你从今天到学期末的总分直接平均，算出来的是你的表现。**从下一步开始，你做过的每个选择，都已经影响了这个总分。** 这就是 Off-policy MC 需要考虑 Importance Sampling（IS）的原因。

再来看一步 Q-learning。你今天选 B，老板给了 4 分，明天处于 $F$。只要同一个 $(s,a)$ 下环境反应不随点餐的人改变，这段转移就能用。至于明天吃哪家，算法已经用 $\max_b Q(s',b)$ 自己算了，没拿你的下一动作当样本。因此标准一步表格 Q-learning 不需要为下一动作乘策略比率。仍要充分覆盖相关动作，函数近似下采样分布也仍然重要。

<details>
<summary>展开公式 · 普通 IS、加权 IS、一步 TD 与方差问题</summary>

若目标策略会选某动作，行为策略也必须有机会选它。环境和初始分布相同时，轨迹概率相除，环境项抵消。评价状态价值时，

$$
\rho_{t:T-1}=\prod_{k=t}^{T-1}
\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}.
$$

评价已指定首个动作的 $Q(s,a)$ 时，首个动作不用重新加权，从 $t+1$ 开始乘。对 $N$ 条独立的相应样本，

$$
\widehat V_{\text{ordinary}}=\frac1N\sum_i\rho_iG_i,\qquad
\widehat V_{\text{weighted}}=\frac{\sum_i\rho_iG_i}{\sum_i\rho_i}.
$$

普通 IS 在相应可积条件下无偏，但长轨迹的乘积可能造成极大甚至无限方差。加权 IS 有限样本通常有偏，在合适条件下一致；分母为零时不能直接相除。

一步状态价值 TD 若用 $b$ 抽到的动作代表 $\pi$，可以用 $\rho_t=\pi(A_t\mid S_t)/b(A_t\mid S_t)$ 加权 TD 误差。Expected SARSA 若已经对目标策略的下一动作完整求和，也不需要给这个求和再乘下一动作比率。判断时先找出究竟哪一个随机量抽自错误的分布。

</details>

## 4. 状态多到没法填表，怎么办？

换回自动驾驶。车距 20.00 米和 20.01 米值得共用大量经验，为每个小数单独建一行，既放不下，也学得太慢。我们可以让函数 $\widehat Q_w(s,a)$ 接收状态和动作，输出一个分数。更新一组共享参数 $w$，相似状态就有机会一起受益，也可能互相干扰。

最简单的情况是把特征加权求和，$\widehat V_w(s)=w^\top x(s)$。更复杂时，特征也可以由神经网络从图像学出。单帧看不出速度，就要结合多帧或历史信息。换成神经网络并不会自动补齐输入中缺少的信息。

$$
w\leftarrow w+\alpha\bigl[Y-\widehat Q_w(s,a)\bigr]\nabla_w\widehat Q_w(s,a).
$$

红色公式又出现了。这次要把误差分给许多参数，梯度告诉我们每个参数该怎么动。用 TD 目标时，通常在这一步把目标当常数，这叫 Semi-gradient。

<details>
<summary>为什么换成函数之后可能发散？展开看线性 MC、TD 和 Deadly Triad</summary>

固定策略下，MC 回归完整回报。线性情形令 $x=x(S_t)$、$x'=x(S_{t+1})$，在矩阵可逆等条件下，

$$
w_{\mathrm{MC}}=\mathbb E[xx^\top]^{-1}\mathbb E[xG_t],
\qquad
\mathbb E[x(x-\gamma x')^\top]w_{\mathrm{TD}}=\mathbb E[xR_{t+1}].
$$

第一式来自均方误差梯度为零，第二式来自平均 TD 更新 $\mathbb E[x\delta_t]=0$。所以即便两者都收敛，也未必得到同一组参数。标准 On-policy 线性 TD 预测在适当条件下收敛到投影 Bellman 不动点。非线性 MC 是回归问题，仍可能遇到非凸优化和步长问题；非线性 TD 即使 On-policy 也没有普遍收敛保证。

考虑两个共享参数的状态，$\widehat V(s)=w$，$\widehat V(s')=2w$。如果只反复更新从 $s$ 到 $s'$、奖励为 0 的记录，

$$
w\leftarrow w+\alpha(2\gamma-1)w.
$$

取 $\gamma=0.9$，每次都把非零参数的绝对值乘以 $1+0.8\alpha$。你刚把左边往目标推近一点，右边的目标却因为共享参数跑得更远了。这个例子特意让更新集中在一个状态，不能代表完整的 On-policy 采样过程。

若下一步就以零奖励终止，混合一步和完整回报后，系数变为 $2\gamma(1-\lambda)-1$。这个例子中 $\lambda>4/9$ 且步长合适时，更新就会朝零收缩。

Off-policy、Bootstrapping 和 Function Approximation 同时出现，称为 Deadly Triad。三者叠加会带来不稳定风险，并不意味着每次训练都必然发散。

</details>

## 5. DQN 的几个改动，分别在修什么？

对离散动作，可以让网络一次读入状态，同时输出所有动作的 $Q$。以游戏为例，几帧画面进去，向左、向右、开火的分数一起出来。用 Q-learning 的目标训练这个网络，就是理解 Deep Q-Network 的起点。

先看常用的带目标网络版本。把转移 $(s,a,r,s',d)$ 放进经验池，$d=1$ 表示真正终止。随机抽一批，在线网络参数为 $w$，目标网络参数为 $\bar w$。

$$
Y=r+\gamma(1-d)\max_b Q_{\bar w}(s',b),
\qquad L(w)=\mathbb E_{\mathcal B}\bigl[(Y-Q_w(s,a))^2\bigr].
$$

**Experience Replay** 让一条经验可以多用几次，随机抽取也能减弱连续画面高度相似的问题。代价是内存开销，旧经验还可能和当前遇到的状态相差很远。

**Target Network** 暂时固定计算目标的那份参数，隔一段时间再从在线网络复制。这样刚调整预测值时，目标不会立刻跟着同一组参数跑。它处理的是训练目标移动太快的问题。

**Double DQN** 接着问，即使目标暂时固定，选最大值会不会偏爱恰好被高估的动作？假如两家店真实水平一样，每次估计都有噪声，我们却总是挑估计更高的那家，再用同一份高分给它定价，结果就容易偏高。Double DQN 把选择和评价分开。

$$
a^*=\arg\max_b Q_w(s',b),\qquad
Y=r+\gamma(1-d)Q_{\bar w}(s',a^*).
$$

**Dueling DQN** 关心的是网络内部怎样表示价值。开车在空旷直路上，许多方向盘微调的效果都差不多。网络可以先估计局面总体好坏，再单独估计各动作相对这个局面的优势。它可以和 Double DQN 同时使用。

<details>
<summary>展开公式 · 表格 Double Q、Dueling 的零均值和两种 Advantage</summary>

表格 Double Q-learning 维护两张表，轮流或随机挑一张更新。例如用第一张选、第二张评，

$$
Y_1=r+\gamma Q_2(s',\arg\max_b Q_1(s',b)).
$$

只更新 $Q_1(s,a)$，换另一张时互换角色，终止时去掉未来项。Double DQN 的目标网络通常从在线网络同步，两者并非完全独立。

理论上的 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ 满足 $\sum_a\pi(a\mid s)A^\pi(s,a)=0$。Dueling 网络若直接把两个输出头相加，给一个头加常数、另一个减同一常数，结果不变。常见解决办法是

$$
Q(s,a)=V(s)+A(s,a)-\frac1{|\mathcal A|}\sum_b A(s,b).
$$

也可以减最大值。减普通平均后，$V$ 头对应各动作输出的算术平均，一般不等于任意策略下的 $V^\pi$。网络仍用合成的 $Q$ 训练，不需要给两个头单独准备标签。

</details>

<details>
<summary>展开看 · Prioritized Replay 为何又要 IS？Rainbow 合并了什么？</summary>

难得遇到的高奖励转移如果淹没在经验池里，可以优先抽取绝对 TD 误差大的样本。设池中有 $N$ 条记录，

$$
p_i=|\delta_i|+\epsilon\quad\text{或}\quad p_i=1/\operatorname{rank}(i),
\qquad P(i)=\frac{p_i^\alpha}{\sum_jp_j^\alpha},
\qquad w_i=(N P(i))^{-\beta}.
$$

排名按误差绝对值从大到小。$\alpha=0$ 恢复均匀抽样。用 $w_i$ 缩放每条样本的损失或更新，$\beta=1$ 时可在期望上校正回均匀经验池目标。实践中常除以最大权重，并在训练后刷新优先级。噪声很大的样本也可能长期有高误差，所以不能把高误差完全等同于高学习价值。

这里校正的是**经验池里哪条记录被抽中**，前面 Off-policy MC 校正的是**轨迹中哪个动作被选中**。所以一步 Q-learning 无需下一动作的策略比率，与 PER 需要采样校正并不矛盾。

Rainbow 将多步目标、Double DQN、优先回放、Dueling、参数噪声探索和回报分布建模结合起来。最后一项 Distributional RL 学的是回报的概率分布，不只预测一个平均值。

</details>

一路走到这里，选动作时我们仍要比较 $Q(s,a)$。如果动作是任意大小的制动力度，怎样一次列出所有可能的分数？下一条路线干脆让网络直接给出动作的选择规则。

*对应课件：COMP4212 Lecture 2.1–2.4，Model-Free Prediction、Model-Free Control、Value Function Approximation、Advanced Tricks for DQNs。*

</details>

<details>
<summary><strong>二、Policy-Based RL｜直接学习怎么选</strong></summary>

## 1. 一定要先知道每个动作值多少吗？

假如今天在 $S$，你问智能体去哪家吃饭。上一条路线会给两家店各打一个分，再比较分数。现在我们让智能体直接回答，去 A 的概率是 70%，去 B 的概率是 30%。

这就是参数化策略 $\pi_\theta(a\mid s)$。参数 $\theta$ 可以是神经网络的权重。离散动作可以输出偏好再接 Softmax；连续动作可以输出高斯分布的均值和标准差，再从中抽取一个动作。多臂老虎机里的 Gradient Bandit，现在多了一个输入，当前状态。

随机性有时本身就很有用。玩石头剪刀布，永远出同一个手势很容易被对手利用。又比如走廊里两个路口在传感器看来完全一样，但一个要左转、另一个要右转。只依赖当前观测的确定性策略可能永远走不出去，随机策略至少有机会离开。当然，如果能补上历史信息，也可以尝试区分这两个路口。

现在的任务是调节 $\theta$，让从起点出发的期望回报越来越高。

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[G_0],
\qquad \theta\leftarrow\theta+\alpha\nabla_\theta J(\theta).
$$

可问题恰好出在这个梯度上。网络把去 B 的概率从 30% 调成了 31%，今天实际吃到的饭并不会因此从 4 分变成 4.01 分。一次离散抽样也没有一条普通的导数链，能从餐厅的评分一路传回网络。

## 2. 不对一顿饭求导，能不能对选中它的概率求导？

先做个只有两种结果的小实验。假设去 B 的概率为 $p$，去 A 的概率为 $1-p$，两种选择之后的平均总回报分别为 $q_B$ 和 $q_A$。暂时把后面的做法固定住，

$$
J(p)=p q_B+(1-p)q_A,\qquad
\frac{dJ}{dp}=q_B-q_A.
$$

我们没有对饭菜求导，只是改变了两种结果在平均数里所占的份量。哪怕每顿饭只能是整数分，平均数依然可以随概率平滑变化。

真正训练时，连 $q_A$ 和 $q_B$ 也不知道。好在我们能记录每次选了什么、当时选它的概率是多少、后来总共得了多少分。把这个思路推广到整条轨迹，就得到 **REINFORCE**。

$$
\boxed{\theta\leftarrow\theta+\alpha
\sum_{t=0}^{T-1}\gamma^t G_t\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)}
$$

先用当前策略走完一幕，从后往前算每一步的回报 $G_t$，再用这些回报给当时的选择加权。这里按从起点计算折扣回报的目标保留 $\gamma^t$。若整幕不折扣，取 $\gamma=1$。

还是那趟两天的旅行。第一天去 B 得 4 分，第二天又去 B 得 9 分。第一天的动作可能影响第二顿饭，所以第一步用 $G_0=12.1$。第二天的动作改变不了昨天的得分，第二步只用 $G_1=9$。这就是 Reward-to-go。

<details>
<summary>展开证明 · 环境模型到底在哪一步消失了？为什么会出现 log π？</summary>

把奖励也写进轨迹。环境和初始分布不直接依赖策略参数时，

$$
p_\theta(\tau)=p_0(s_0)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)p(s_{t+1},r_{t+1}\mid s_t,a_t).
$$

利用 $\nabla p=p\nabla\log p$，在可交换求导与积分的条件下，

$$
\begin{aligned}
\nabla_\theta J
&=\int G_0(\tau)\nabla_\theta p_\theta(\tau)\,d\tau\\
&=\mathbb E_\tau[G_0\nabla_\theta\log p_\theta(\tau)]\\
&=\mathbb E_\tau\left[G_0\sum_t\nabla_\theta\log\pi_\theta(A_t\mid S_t)\right].
\end{aligned}
$$

取对数把乘积拆成求和。固定一条轨迹求导时，环境项不含 $\theta$，导数为零。环境仍会影响采集到哪条轨迹，只是估计这个梯度不需要知道它的公式。

给定动作发生前的历史，当前得分函数的条件期望为 $\sum_a\nabla_\theta\pi_\theta(a\mid s)=0$。因此把已经发生的奖励乘上当前得分函数，取期望后为零。去掉这些项就把第 $t$ 步的权重从 $G_0$ 换成 $\gamma^tG_t$。

离散抽样使朴素的路径求导行不通，但不能据此断言所有随机采样都不能反传。第三条路线里的 SAC 会给出连续动作的另一种做法。

</details>

### Policy Gradient 和 REINFORCE，为什么一个写 Q，一个写 G？

同一状态下做同一动作，后来可能有很多种结果。把这些未来取条件平均，就得到 $Q^\pi$。因此上面的梯度也能写成

$$
\nabla_\theta J=
\mathbb E_{\pi_\theta}\!\left[
\sum_t\gamma^t Q^{\pi_\theta}(S_t,A_t)
\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right].
$$

**Policy Gradient 给出要估计的方向，REINFORCE 用一条真实经历的 $G_t$ 估计其中的 $Q^\pi$。** 如果让另一个网络来估计这部分，就走向了第三条路线。区别在于拿什么评价一次动作。

<details>
<summary>展开看 · 为什么课件有时对 J 求导，有时对 V 求导，有时连求和都不写？</summary>

从固定起点出发，$J(\theta)=V^{\pi_\theta}(s_0)$。起点随机且分布固定时，$J=\mathbb E_{s_0\sim p_0}[V^\pi(s_0)]$。直接对 $V^\pi(s)=\sum_a\pi_\theta(a\mid s)Q^\pi(s,a)$ 求导，有

$$
\nabla V^\pi(s)=\sum_a\nabla\pi_\theta(a\mid s)Q^\pi(s,a)
+\gamma\sum_{a,s'}\pi_\theta(a\mid s)P(s'\mid s,a)\nabla V^\pi(s').
$$

第二项包含未来所有动作的影响。不断展开，正好得到正文按时间求和的形式。

继续型折扣任务可定义 $d_\gamma^\pi(s)=(1-\gamma)\sum_{t\ge0}\gamma^t\Pr_\pi(S_t=s)$。这时

$$
\nabla J=\frac1{1-\gamma}
\mathbb E_{s\sim d_\gamma^\pi,\,a\sim\pi}
[Q^\pi(s,a)\nabla\log\pi_\theta(a\mid s)].
$$

时间权重已经装进了状态分布。若采用平稳分布下的平均奖励目标，平稳分布满足 $d^\pi=d^\pi P^\pi$，相应定理用差分动作价值。不同目标和分布的常数不能随意混用。

</details>

## 3. 只要吃饭得正分，就应该鼓励这次选择吗？

假设两家店的饭永远都是正分。即便你这趟旅行表现很差，原始 REINFORCE 里的 $G_t$ 仍可能为正。长期平均后算法能比较出好坏，但单次更新的信号可能非常嘈杂。

一个更贴近日常判断的问法是，**在当时的处境里，这一次比平常好多少？**

$$
G_t\quad\longrightarrow\quad G_t-b(S_t),
\qquad A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

$b$ 叫 Baseline。若从这个状态出发平时能拿 15 分，本次只得 12.1 分，相对表现就是 $-2.9$。若平时只能拿 10 分，同样的 12.1 分就值得鼓励。比较时必须使用同一任务和剩余时长。

用 $V^\pi$ 当参照，$G_t-V^\pi(S_t)$ 就是 Advantage 的一次样本估计。它表达了指定这一步，相比按原策略随机选，究竟多赚了多少。

<details>
<summary>展开证明 · 减掉基线为什么无偏？V 一定是方差最小的基线吗？</summary>

令 $g=\nabla_\theta\log\pi_\theta(A\mid s)$，在策略更新中把基线视为常数。只要给定状态后基线不依赖抽中的动作，

$$
\mathbb E[b(s)g\mid s]=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=0.
$$

所以期望梯度不变。对单步梯度向量，要最小化条件方差的迹，可最小化 $\mathbb E[(G-b)^2\|g\|^2\mid s]$。对 $b$ 求导并令其为零，

$$
-2\mathbb E[(G-b)\|g\|^2\mid s]=0,\qquad
b^*(s)=\frac{\mathbb E[G\|g\|^2\mid s]}{\mathbb E[\|g\|^2\mid s]}.
$$

分母非零时，这个最优基线按梯度大小加权。若权重与回报条件不相关，才简化成 $V^\pi(s)$。状态价值通常更容易估计，因此很常用。

</details>

## 4. 方向对了，为什么还可能越改越差？

一次梯度只告诉我们当前位置附近往哪里动。今天调高了去 B 的概率，明天更常到达 $F$，于是整套策略将来遇到的状态也变了。如果只看旧策略收集的经历，一口气把行为改得太多，旧经验给出的判断就可能失准。

问题还在于，参数移动同样的距离，动作分布未必改变同样多。于是我们改问，能否直接限制新旧策略的概率分布差多远？

### Natural Policy Gradient 和 TRPO

**Natural Policy Gradient** 用 KL 散度衡量策略变化，在相同的局部变化预算下，选择预计能带来最大改善的参数方向。**TRPO** 进一步构造一份用旧数据计算的近似目标，并给新旧策略的平均 KL 散度设一个上限。允许更新的区域称为 Trust Region。

先定义一个每次都能从旧记录算出的比值，

$$
u_t(\theta)=\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\mathrm{old}}(A_t\mid S_t)}.
$$

若当初去 B 的概率是 0.3，新策略想调到 0.6，比值就是 2。对旧数据中的这一步，新策略会给两倍权重。但它只修正给定状态下选动作的概率，不能自动把旧策略到达各状态的频率也改过来。这正是需要限制更新幅度的原因之一。

<details>
<summary>展开推导 · 轨迹重要性采样、策略改进恒等式与 TRPO 的近似</summary>

假设旧策略覆盖新策略的选择。若直接用旧轨迹估计新策略的整条轨迹期望，精确比率为 $\prod_t u_t$。轨迹越长，这个乘积就越容易出现巨大波动。

另一种做法是利用旧策略的优势。将 $A^{\mathrm{old}}$ 写成一步奖励加折扣后的未来价值再减当前价值，在新策略下对时间求和，中间价值相消，得到

$$
J(\pi)-J(\pi_{\mathrm{old}})=
\frac{1}{1-\gamma}\mathbb E_{s\sim d_\gamma^\pi,\,a\sim\pi}
[A^{\mathrm{old}}(s,a)].
$$

把动作改成旧策略采样，需要乘 $u_t$。此时状态仍来自新策略。再把它近似换成旧状态分布，忽略与参数无关的常数，就得到 TRPO 常用的代理目标，

$$
\max_\theta\ \mathbb E_{\mathrm{old}}[u_t(\theta)\widehat A_t],
\qquad
\mathbb E_{s\sim d_{\mathrm{old}}}
[D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))]\le\delta.
$$

为什么策略接近时近似更合理？若同一状态下两者能以至少 $1-\epsilon$ 的概率选出相同动作，耦合两条轨迹，前 $t$ 步发生分歧的概率至多为 $1-(1-\epsilon)^t\le t\epsilon$。这也说明偏差会随时间累积。理论上可以从代理目标扣掉误差上界，优化保守下界，这就是 Minorize–Maximize 的直觉。实践中的平均 KL 约束和有限样本不保证每次回报都提高。

</details>

<details>
<summary>展开推导 · KL、Fisher 矩阵与自然梯度的步长</summary>

记目标梯度为 $g$，参数改变量为 $x$。新旧策略重合处 KL 为零，一阶导数也为零。正则条件下二阶项由 Fisher 信息矩阵 $F$ 给出。记 $z=\nabla\log\pi_{\mathrm{old}}(a\mid s)$ 为旧参数处的得分向量，

$$
F=\mathbb E_{\mathrm{old}}[zz^\top],\qquad
\overline D_{\mathrm{KL}}\approx\tfrac12 x^\top F x.
$$

把目标一阶展开，求 $\max_x g^\top x$，满足 $\tfrac12 x^\top F x\le\delta$。当 $F$ 正定且 $g\ne0$ 时，拉格朗日条件给出 $g=\lambda Fx$，代回边界可得

$$
x^*=\sqrt{\frac{2\delta}{g^\top F^{-1}g}}\,F^{-1}g.
$$

$F^{-1}g$ 是自然梯度方向，前面的系数控制步长。实际实现可用阻尼、共轭梯度和回溯线搜索，避免显式求逆并检查实际 KL。

</details>

### PPO 为什么要同时写 min 和 clip？

PPO 的一种做法是在代理目标上减去 KL 惩罚，实际变化太大就调高惩罚系数，太小就调低。另一种常用做法直接改变目标，让算法在某个方向上改得够多以后，不再因继续走远而获得额外好处。

$$
L^{\mathrm{clip}}(\theta)=\mathbb E_{\mathrm{old}}\!\left[
\min\left(u_t\widehat A_t,\,
\operatorname{clip}(u_t,1-\epsilon,1+\epsilon)\widehat A_t\right)\right].
$$

取 $\epsilon=0.2$。先不管期望，只看一条记录。

| 当时的表现 | 新旧概率比 | 两项取较小值 | 这意味着什么？ |
|---|---:|---:|---|
| $\widehat A=+1$ | 1.5 | $\min(1.5,1.2)=1.2$ | 好动作已经多选了不少，再增加没有额外奖励 |
| $\widehat A=-1$ | 0.5 | $\min(-0.5,-0.8)=-0.8$ | 坏动作已经少选了不少，再减少没有额外奖励 |
| $\widehat A=-1$ | 1.5 | $\min(-1.5,-1.2)=-1.5$ | 坏动作反而更常选，保留这笔惩罚 |

所以 PPO 并没有强制所有概率比都留在区间里。它裁剪的是这条样本对目标的改善激励。实际训练常在一批新数据上做几轮小批量更新，然后重新采样。

这里把 PPO 放在策略这条线，是为了讲它怎样约束策略更新。实践中常用另一个网络来算优势。这个网络怎样学、怎样和策略配合，就是第三条线的内容。

*对应课件：COMP4212 Lecture 3.1、3.3，Policy Gradient 与 Advanced Policy Gradient。*

</details>

<details>
<summary><strong>三、Actor-Critic｜策略和价值一起学</strong></summary>

## 1. 一个负责选，一个负责判断这次选得怎样

如果只读了引入，可以从这里直接开始。我们今天处在 $S$，选 B 得了 4 分，明天到了 $F$。到底该不该提高以后在 $S$ 去 B 的概率？

只看今天的 4 分，可能低估了明天加菜的好处。等整个学期结束再判断，又太晚。于是我们同时学两个函数。

- **Actor** 是策略 $\pi_\theta(a\mid s)$，负责做选择。
- **Critic** 是 $V_w(s)$ 或 $Q_w(s,a)$，负责估计继续按这套策略走下去的回报，并给 Actor 提供更新信号。

先用一个估计状态价值的 Critic。假设它现在认为 $V_w(S)=50$，$V_w(F)=60$。吃完今天这一顿，它就能给出一个判断。

$$
\delta=4+0.9\times60-50=8.
$$

在这个判断下，今天的结果比出发前预计的好 8 分。同一个 8 可以做两件事。Critic 把出发前的估计往 58 调；Actor 则朝提高在 $S$ 选 B 的概率的方向调整。

$$
\begin{aligned}
w&\leftarrow w+\alpha_c\delta\nabla_w V_w(s),\\
\theta&\leftarrow\theta+\alpha_a\delta\nabla_\theta\log\pi_\theta(a\mid s).
\end{aligned}
$$

这是常见的单步在线更新，状态的采样权重按所用目标处理。上式没有要求 Actor 知道老板为什么给 4 分，也没有要求我们先把 Critic 训练到完美。它的风险同样直观，假如 Critic 严重高估了明天的加菜资格，Actor 就可能被它带偏。

**把策略和价值一起学，关键在于评价结果会反过来影响策略。** Actor 改了，以后常去的餐厅和后续行为也会变，Critic 得跟上。仅有两个同时训练的网络，还不能说明它们具备这种关系。

<details>
<summary>为什么 TD Error 可以充当 Advantage？用 Q Critic 时又怎样更新？</summary>

定义 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$。若 $V_w=V^\pi$，对固定的状态和动作取条件期望，

$$
\mathbb E[\delta\mid s,a]=
\mathbb E[r+\gamma V^\pi(s')\mid s,a]-V^\pi(s)
=Q^\pi(s,a)-V^\pi(s).
$$

一次 TD Error 是带噪声的优势样本。若 $V_w=V^\pi+e$，它的条件偏差就是 $\gamma\mathbb E[e(s')\mid s,a]-e(s)$。

也可以直接拟合 $Q_w$。从当前策略抽 $a'\sim\pi_\theta(\cdot\mid s')$，构造 $Y=r+\gamma(1-d)Q_w(s',a')$。固定目标，用 $\tfrac12(Y-Q_w(s,a))^2$ 更新 Critic。Actor 可用 $Q_w(s,a)$ 给得分函数加权，也可减去状态基线。这里目标在评价当前策略，并没有对下一动作取最大值。

</details>

## 2. 从一步到一小段经历，A2C 和 A3C 在改什么？

开头第二天又吃到了 9 分。与其完全相信第一天结束时对 $F$ 的估计，为什么不把这笔已经到手的 9 分也用进去？

沿用同一张价值表，尚未结束时，两步目标为 $4+0.9\times9+0.9^2\times60=60.7$，对应优势从 8 变成 $60.7-50=10.7$。**Advantage Actor-Critic（A2C）** 就可以用这样一小段实际回报加末端价值，给前面的动作打分。

$$
Y_t=\sum_{j=0}^{n-1}\gamma^jR_{t+j+1}+\gamma^n V_w(S_{t+n}),
\qquad \widehat A_t=Y_t-V_w(S_t).
$$

真正终止时，末端价值为 0。仅仅因为这批数据收集完了而暂停，环境还会继续，则通常要保留末端价值。

- **A2C** 可以让多个环境各跑一小段，等大家交齐数据后同步更新。
- **A3C** 让不同工作线程各自收集数据并异步提交更新。这样能减弱单条轨迹的连续相关性，但不同线程计算梯度时使用的参数可能已经落后。

<details>
<summary>展开实现 · 为什么 Actor 和 Critic 的损失里有些量要停止梯度？</summary>

记 $\operatorname{sg}$ 为保留数值、停止对该量求导。用最小化损失的写法，一种典型实现是

$$
L_V=\tfrac12\mathbb E[(V_w(S_t)-\operatorname{sg}(Y_t))^2],
\quad
L_\pi=-\mathbb E[\log\pi_\theta(A_t\mid S_t)\operatorname{sg}(\widehat A_t)].
$$

价值目标可以用完整回报、多步回报或一步 TD。Actor 这一步把优势当成评价信号，否则微分会多出沿优势估计器传播的项。若共享一部分特征网络，可将两项加权，并减去熵奖励来鼓励探索。共享参数仍能分别收到两种损失的梯度。

在线收一小批、更新一次，和从存了很久的经验池里反复抽样并不等价。拿旧动作直接代入当前随机策略的 On-policy 梯度，通常有分布偏差。要复用旧数据，需要合适的校正或专门的 Off-policy 目标。

</details>

## 3. 动作连续时，能否直接告诉 Actor 该多踩一点还是少踩一点？

换回自动驾驶。动作是刹车力度，从 0 到 1。把它切成 10 档，DQN 就能比较这 10 个分数。可如果同时控制转向、油门和刹车，每个控制量切成 10 档，就有 $10^3$ 种组合。精度再提高，枚举的代价很快就会变得难以接受。

现在让 Actor 直接输出一个数 $a=\mu_\theta(s)$。假设当前输出 0.3，Critic 对这一带的估计是，力度稍微增加一点，长期价值会更高。那就可以顺着 Critic 给出的斜率调整 Actor。

$$
\nabla_\theta Q_w(s,\mu_\theta(s))
=\nabla_\theta\mu_\theta(s)\,
\left.\nabla_aQ_w(s,a)\right|_{a=\mu_\theta(s)}.
$$

这里按链式法则的常用记号书写，向量情形按相应雅可比矩阵收缩。**我们求导经过的是自己训练出来的 Critic 和 Actor。真实汽车、前车司机和路面都不在这条反向传播路径上。** 这就是 Deterministic Policy Gradient（DPG）的核心直觉。

<details>
<summary>展开推导 · 从单个状态的链式法则，到确定性策略梯度定理</summary>

由 $V^\mu(s)=Q^\mu(s,\mu_\theta(s))$，改变参数既影响当前动作，也影响未来状态上的决策。记当前动作这条路径的贡献为 $g_\theta(s)$，即正文链式法则右边把 $Q_w$ 换成真实的 $Q^\mu$。在适当光滑性条件下，

$$
\nabla_\theta V^\mu(s)=g_\theta(s)+
\gamma\mathbb E_{s'\mid s,\mu_\theta(s)}[\nabla_\theta V^\mu(s')].
$$

继续展开未来项，得到

$$
\nabla_\theta J=
\sum_{t\ge0}\gamma^t\mathbb E_{S_t\sim p_t^\mu}[g_\theta(S_t)]
=\frac1{1-\gamma}\mathbb E_{s\sim d_\gamma^\mu}[g_\theta(s)].
$$

这解释了为什么定理里只需要局部动作导数，却依然考虑未来影响。DDPG 用学出来的 $Q_w$ 和经验池的状态分布近似更新，它一般不等于原始 On-policy 起点目标的精确无偏梯度。

</details>

### DDPG 从经验池抽了一条旧记录，为什么又不用旧动作？

假设昨天 Actor 输出 0.3，加了探索噪声以后，实际踩了 0.4。今天抽出这条记录时，网络已经变了，对同一状态输出 0.5。到底用 0.4 还是 0.5？

**两个都用，但回答的问题不同。** DDPG（Deep Deterministic Policy Gradient）用在线 Actor、在线 Critic，加上各自缓慢跟随的目标网络。记带横线的参数为目标参数。

| 环节 | 动作从哪里来？ | 为什么？ |
|---|---|---|
| 与环境交互 | 当时的 Actor 加探索噪声，实际执行 0.4 | 确定性策略也需要探索 |
| 更新 Critic 的预测 | 经验池里的旧动作 0.4 | 记录里的奖励和下一状态是踩了 0.4 才产生的 |
| 构造 Critic 的目标 | 在下一状态 $s'$ 用目标 Actor 重新选 | 估计从下一步开始继续行动的价值 |
| 更新 Actor | 在旧状态 $s$ 上让当前 Actor 输出 0.5 | 要改进的是今天的网络 |

$$
Y=r+\gamma(1-d)Q_{\bar w}(s',\mu_{\bar\theta}(s')),
\qquad L_Q=\mathbb E_{\mathcal B}[(Q_w(s,a)-Y)^2].
$$

$$
L_\mu=-\mathbb E_{s\sim\mathcal B}[Q_w(s,\mu_\theta(s))].
$$

最小化 $L_\mu$ 时，Critic 的参数保持不动，但必须保留它对动作的导数。若连这个导数也切断，Actor 就收不到关于刹车力度的任何建议了。

目标网络各自做软更新，例如 $\bar w\leftarrow(1-\tau)\bar w+\tau w$，Actor 同理，通常 $\tau$ 很小。目标跟得慢一些，Critic 正在追赶的数值就不会随每次更新剧烈跳动。

## 4. TD3 为什么要两个 Critic，还要让 Actor 等一等？

想象 Critic 在刹车力度 0.53 附近错误地预测出一个很窄的高峰。Actor 会认真地朝那里爬，哪怕那个高峰完全是拟合误差。随后错误的高分又进入下一轮 TD 目标，偏差就可能积累。

**Twin Delayed DDPG（TD3）** 围绕这件事做三处修改。

1. **Clipped Double Q**。训练两个 Critic，构造目标时取两个目标 Critic 估计里较小的那个，缓和高估，也可能带来低估。
2. **Delayed Policy Updates**。让 Critic 多更新几次，Actor 和目标网络再跟进，减少策略紧追暂时误差的机会。
3. **Target Policy Smoothing**。给下一状态的目标动作加一点受限噪声，让狭窄尖峰不那么容易抬高学习目标。

$$
\widetilde a'=\operatorname{clip}\bigl(\mu_{\bar\theta}(s')+
\operatorname{clip}(\epsilon,-c,c),a_{\min},a_{\max}\bigr),
\quad \epsilon\sim\mathcal N(0,\sigma^2 I).
$$

$$
Y=r+\gamma(1-d)\min_{i=1,2}Q_{\bar w_i}(s',\widetilde a').
$$

两个 Critic 都拟合同一个目标，Actor 通常沿第一个 Critic 的梯度更新。这里的平滑噪声只用于训练目标，和真正开车收集经验时的探索噪声用途不同。

<details>
<summary>容易混淆 · Double Q-learning、Double DQN 和 TD3 到底哪里“双”？</summary>

| 方法 | 怎样选择或生成下一动作？ | 怎样评价？ |
|---|---|---|
| Double Q-learning | 用其中一张表选最大值 | 另一张表打分，轮换角色 |
| Double DQN | 在线 Q 网络选最大值 | 目标 Q 网络打分 |
| TD3 | 目标 Actor 给动作并做平滑 | 两个目标 Critic 分别打分，取较小值 |

DDPG 自己就有目标网络，但在线 Critic 和它的慢速副本无法替代 TD3 的两个分别训练的 Critic。TD3 的两个 Critic 各有自己的目标副本。

</details>

## 5. SAC｜如果希望策略自己保留探索能力呢？

DDPG 和 TD3 的 Actor 对同一状态给出一个确定动作，探索可以在执行时另外加噪声。现在换个想法。两套策略都能稳定跟车，一套只接受唯一的刹车力度，另一套在一段合适的范围内都能表现得很好。能不能让学习目标本身就偏爱后面这种保留选择余地的做法？

**Maximum Entropy RL** 在奖励之外加入策略熵。对离散动作，$\mathcal H(\pi)=-\sum_a\pi(a)\log\pi(a)$。连续动作使用相应密度的微分熵。

$$
J_{\mathrm{soft}}=\mathbb E_\pi\!\left[\sum_t\gamma^t
\bigl(R_{t+1}+\alpha_{\mathrm{ent}}\mathcal H(\pi(\cdot\mid S_t))\bigr)\right].
$$

温度 $\alpha_{\mathrm{ent}}$ 越大，策略越重视保留多种选择。它控制的是目标中熵的权重，和前面更新价值表的学习率不是同一个量。**Soft Actor-Critic（SAC）** 用随机 Actor 和软价值估计来优化这一目标，也可以复用经验池。

<details>
<summary>展开公式 · Soft Value、常见双 Q 版本和连续动作的重参数化</summary>

给定状态，软价值把动作价值和熵放在同一个期望里，

$$
V^\pi_{\mathrm{soft}}(s)=\mathbb E_{a\sim\pi}
[Q^\pi_{\mathrm{soft}}(s,a)-\alpha_{\mathrm{ent}}\log\pi(a\mid s)].
$$

常见的双 Q 版本从当前策略抽取 $a'\sim\pi_\theta(\cdot\mid s')$，用

$$
Y=r+\gamma(1-d)\left[
\min_iQ_{\bar w_i}(s',a')-\alpha_{\mathrm{ent}}\log\pi_\theta(a'\mid s')\right].
$$

Critic 用历史动作拟合目标。Actor 在经验池状态上重新采样当前动作，最小化

$$
L_\pi=\mathbb E_{s\sim\mathcal B,\,a\sim\pi_\theta}
[\alpha_{\mathrm{ent}}\log\pi_\theta(a\mid s)-\min_iQ_{w_i}(s,a)].
$$

例如先抽与参数无关的噪声 $\xi\sim\mathcal N(0,I)$，再计算 $a=\tanh(\mu_\theta(s)+\sigma_\theta(s)\odot\xi)$。对固定噪声，动作是参数的可微函数，因此可以沿动作路径反传。计算对数密度时还需计入变换的雅可比修正。

这也回答了第二条路线里留下的问题。离散类别抽样通常不能直接沿动作反传；能重参数化的连续策略则可以。两者都不要求对真实环境求导。

</details>

## 6. 三条路走到最后，究竟哪里不同？

让我们最后一次回到那顿 4 分的午饭。假设 $V(S)=50$、$V(F)=60$，从 $S$ 去 B 后到了 $F$。只凭这一条转移，三种做法会问不同的问题。

| 路线 | 拿到这条记录后做什么？ | 真正选动作时靠谁？ |
|---|---|---|
| Value-Based | 例如用一步目标修正 $Q(S,B)$，以后再与 A 比较 | 价值表或价值网络加动作选择规则 |
| 直接 Policy Gradient | 例如 REINFORCE 等到完整回报，再调整当时去 B 的概率 | 策略本身 |
| Actor-Critic | 用 $4+0.9\times60-50=8$ 修正评价，并指导策略更新 | Actor，训练中由 Critic 提供反馈 |

最后有个很实用的判断方法。**看见一个神经网络，先别数有几层，先问它输出的数字是什么，以及这个数字被谁用来更新什么。** 输出每个动作的分数、输出选择动作的概率、输出用来评价另一个网络的价值，可能长得很像，承担的任务却完全不同。

从第一篇的老虎机走到这里，我们已经会用真实经历更新价值，也会用它改变策略。接下来如果还想让同一条经历发挥更多作用，能不能顺便学会预测老板明天会不会加菜，再利用学出来的规则，像上一篇那样提前规划？这就是后面学习环境模型的起点。

*对应课件：COMP4212 Lecture 3.2、3.4，Actor Critic 与 Continuous Controls。三条路线的共同基础来自 Lecture 2.1–2.4、3.1–3.4，Long Chen，HKUST。*

</details>
