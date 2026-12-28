<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>COMP4212 · Introduction</title><style>
body{margin:auto;max-width:850px;padding:5vw 4vw 25vh;color:#203448;font:17px/1.88 system-ui,sans-serif}header{color:#08776e;letter-spacing:2px;font:bold 14px system-ui}h1,h2,h3{line-height:1.4;color:#132e48}h1{font-size:clamp(26px,4vw,38px)}h2{margin-top:2em}h3{margin-top:1.7em}details{margin:14px 0;border:1px solid #cadede;border-radius:9px;padding:0 16px;min-width:0}summary{cursor:pointer;padding:13px 0;color:#076861;font-weight:650;line-height:1.55}summary:hover{color:#144996}details[open]{padding-bottom:10px}details details{background:#f6f9fc}details details summary{color:#345379;font-size:16px}math[display=block]{display:block;overflow-x:auto;padding:10px 0;text-align:center}math:has(menclose){color:#b42a32}table{display:block;overflow:auto;border-collapse:collapse;font-size:16px}td,th{padding:8px 12px;border-bottom:1px solid #cbd8df}th{background:#ecf4f3}strong{color:#084c59}li{margin:8px 0}hr{border:0;border-top:1px solid #d0dddd} @media(max-width:600px){body{font-size:16px}details{padding:0 10px}summary{font-size:15px}ul,ol{padding-left:20px}}
img{max-width:100%;height:auto}figure{margin:0}figcaption{display:none}</style><body><header>COMP 4212　 /　 REINFORCEMENT LEARNING</header><p>强化学习的最终目的,
就是要研究一个智能体如何通过与环境交互，逐渐学会做出最优的决策</p>
<p>一、从真实世界到数学抽象。</p>
<p>比如，我们希望训练一辆能够自主驾驶的汽车。</p>
<p>真实的驾驶环境中存在大量的信息： - 道路的形状 - 周围的车辆 -
行人的行为 - 天气和光照 - 交通信号灯 - 汽车自身的速度和加速度 -
甚至路面材料、轮胎磨损程度
我们显然不可能在一开始就完整地描述整个真实世界。</p>
<p>因此，我们需要对这个世界进行抽象、简化。</p>
<p>一种最直观的方式，就是人为选取一些我们认为重要的特征：
<math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mi>t</mi></msub><mo>=</mo><mrow><mo stretchy="true" form="prefix">[</mo><mtable><mtr><mtd columnalign="center" style="text-align: center"><msub><mi>v</mi><mi>t</mi></msub></mtd></mtr><mtr><mtd columnalign="center" style="text-align: center"><msub><mi>a</mi><mi>t</mi></msub></mtd></mtr><mtr><mtd columnalign="center" style="text-align: center"><msub><mi>d</mi><mi>t</mi></msub></mtd></mtr><mtr><mtd columnalign="center" style="text-align: center"><msub><mi>l</mi><mi>t</mi></msub></mtd></mtr></mtable><mo stretchy="true" form="postfix">]</mo></mrow></mrow><annotation encoding="application/x-tex">
s_t=
\begin{bmatrix}
v_t\\
a_t\\
d_t\\
l_t
\end{bmatrix}
</annotation></semantics></math>
分别表示速度、加速度、前车距离和车道状态。</p>
<p>这样，我们就将一个复杂的真实环境转换成了一个可以被数学处理的对象。</p>
<p>但是，这里紧接着可以提出你的第二个问题。
如果每进入一个新的环境，我们都需要人为设计大量的特征，那么听起来就违背了强化学习当中,
让机器自主规划的初衷</p>
<p>这就可以自然引出 Representation Learning（表示学习）。</p>
<p>二、对真实世界进行架构</p>
<p>笔者在这里把强化学习与数学进行类比: 根据笔者对于数学浅薄理解,
数学被建立之前, 我们不知道怎样去规范地描述这个世界,
好比是原始人对着两堆特别多的石头判断哪个更多,
如果没有“数字”这样基本的框架, 单凭感受, 是很难说清石头的数量的.
之前的数学家利用他们建立好的数学架构去描述这个世界，同样的,
我们也需要建立起我们自己的一套理论或者说系统，让这个智能体能够根据我们建立的这个框架，在这个框架上去真正地理解这个环境,
当然rl的基本框架是由之前的巨人们不断丰富、完善的,
笔者在这里只是写一写自己的理解.</p>
<p>那么废话不多说, 先引入rl的一个基本概念: 状态state</p>
<blockquote>
<p>State is the information used to determine what happens next.</p>
</blockquote>
<p><strong>1. State（状态）</strong></p>
<p>还是拿刚才自动驾驶的例子来说。假设我告诉你，现在你和前车的距离是 20
米，你能判断出自己该不该踩刹车吗？</p>
<p>可能有点难。那我再告诉你，一秒钟之前，你和前车的距离是 30
米。现在你知道两辆车正在迅速靠近了。可如果一秒钟之前的距离是 10
米呢？同样是现在相距 20 米，这两种情况下你做出的判断很可能截然不同。</p>
<p>这个例子也暴露了笔者在第一部分选取特征时遗漏的一个信息。即使知道了自己车子的速度和加速度，我们依然未必知道，<strong>我和前车之间的距离是怎么变化的。</strong></p>
<p>摄像头在某一时刻拍到的画面，是智能体获得的一次观测（Observation）。智能体可以把连续几帧画面放在一起，估计两辆车的相对速度，再结合当前车距等信息，形成自己用来做决策的状态（Agent
State）。</p>
<p>那环境本身的状态（Environment
State）呢？假设我们在电脑里模拟驾驶，模拟器可能记录了每辆车的位置、速度，甚至前车司机什么时候准备刹车。模拟器用这些信息决定下一刻会发生什么，而我们坐在驾驶座上，未必能看到这些信息。</p>
<p>这就会有s_t<sup>e与s_t</sup>a的区别,
其中环境状态与agent状态相等的一个例子就是围棋.</p>
<details>
<summary>
展开公式 · 如何从历史信息得到状态？
</summary>
<p>把截至当前的观测、动作和奖励记作历史
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>h</mi><mi>t</mi></msub><annotation encoding="application/x-tex">h_t</annotation></semantics></math>。在时刻
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>
做出动作之前，我们有</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>h</mi><mi>t</mi></msub><mo>=</mo><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>o</mi><mn>0</mn></msub><mo>,</mo><msub><mi>a</mi><mn>0</mn></msub><mo>,</mo><msub><mi>r</mi><mn>1</mn></msub><mo>,</mo><msub><mi>o</mi><mn>1</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>a</mi><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>,</mo><msub><mi>r</mi><mi>t</mi></msub><mo>,</mo><msub><mi>o</mi><mi>t</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
h_t=(o_0,a_0,r_1,o_1,\ldots,a_{t-1},r_t,o_t).
</annotation></semantics></math></p>
<p>智能体的内部状态可以写成</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>s</mi><mi>t</mi><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi></mrow></msubsup><mo>=</mo><mi>f</mi><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>h</mi><mi>t</mi></msub><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
s_t^{\mathrm{agent}}=f(h_t).
</annotation></semantics></math></p>
<p>比如，用前后两次测得的车距估计车距的变化率，就是一个很简单的
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>f</mi><annotation encoding="application/x-tex">f</annotation></semantics></math>。这个函数也可以由神经网络来学习。</p>
<p>至于我们选出来的信息是否已经足够用来预测下一步，后面讲 Markov
Property 时再讨论。</p>
</details>
<p><strong>2. Action（动作）</strong></p>
<p>现在，我们知道车距正在迅速缩小了。接下来能做什么？</p>
<p>如果只考虑跟车，我们可以规定智能体每次从“加速、保持速度、减速”中选一个。再进一步，如果我们希望它自己决定刹车踩多深，也可以让它在
0 到 1 之间选一个数，表示制动力度。</p>
<p>所以，同样是教一辆车跟车，我们既可以把动作设计成几个离散的选项，也可以允许它在一个连续的范围内取值。这个区别在后面讨论如何选出最优动作时会变得很重要。</p>
<p><strong>3. Transition（状态转移）</strong></p>
<p>假设智能体决定轻踩刹车。一秒之后，车距一定会变大吗？</p>
<p>未必。如果前车同时急刹车，哪怕我们已经开始减速，车距也可能继续缩小。这就涉及状态转移。给定当前的状态和我们采取的动作，环境接下来可能进入哪些状态？每种情况出现的概率有多大？</p>
<p><strong>4. Reward（奖励）</strong></p>
<p>假如车距真的变大了，这次刹车就一定值得鼓励吗？</p>
<p>如果我们只奖励车距增大，车子停在原地，看着前车越开越远，没准儿还能一直得分。可我们一开始想教它的是跟车。</p>
<p>所以，我们可以在模拟器里设定一个合理的跟车距离范围，保持在范围内就给正奖励，靠得太近就扣分，频繁急刹车也扣分。这个由环境反馈给智能体的数值，就是
Reward。至于怎样设计奖励，才能让智能体学到我们真正想要的行为，光是这个跟车的例子就已经值得琢磨了。</p>
<details>
<summary>
展开公式 · 一次交互中，状态、动作、转移和奖励如何联系起来？
</summary>
<p>为了方便，下面先假设智能体能观测到完整的环境状态。智能体在状态
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>s</mi><mi>t</mi></msub><annotation encoding="application/x-tex">s_t</annotation></semantics></math>
下执行动作
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mi>t</mi></msub><annotation encoding="application/x-tex">a_t</annotation></semantics></math>，环境给出下一个状态
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">s_{t+1}</annotation></semantics></math>
和奖励
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>r</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">r_{t+1}</annotation></semantics></math>。</p>
<p>在离散的马尔可夫决策过程中，状态转移概率写作</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>P</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mi>′</mi><mo>∣</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><mo>Pr</mo><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>S</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mi>s</mi><mi>′</mi><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo>,</mo><msub><mi>A</mi><mi>t</mi></msub><mo>=</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
P(s&#39;\mid s,a)=\Pr(S_{t+1}=s&#39;\mid S_t=s,A_t=a).
</annotation></semantics></math></p>
<p>如果我们还关心这次转移伴随的奖励，就可以把两者放在一起描述</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mi>′</mi><mo>,</mo><mi>r</mi><mo>∣</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><mo>Pr</mo><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>S</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mi>s</mi><mi>′</mi><mo>,</mo><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mi>r</mi><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo>,</mo><msub><mi>A</mi><mi>t</mi></msub><mo>=</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
p(s&#39;,r\mid s,a)=\Pr(S_{t+1}=s&#39;,R_{t+1}=r\mid S_t=s,A_t=a).
</annotation></semantics></math></p>
<p>这就是后文会用到的环境动态（Dynamics）。这里的
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mi>t</mi></msub><annotation encoding="application/x-tex">a_t</annotation></semantics></math>
表示动作，第一部分向量里的
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mi>t</mi></msub><annotation encoding="application/x-tex">a_t</annotation></semantics></math>
表示汽车的加速度。</p>
</details>
<p>三、What Is the Most Fundamental Structure?</p>
<p>讲到这里，我们已经能描述这辆车是怎样和环境交互的了。可回过头来想一想，<strong>我们究竟希望这辆车学会什么？</strong></p>
<p>假设现在两辆车的距离是 20
米，而且还在迅速缩小。我们可以围绕这件事问三个不同的问题。</p>
<p><strong>1. Policy（策略）—— 我现在应该怎么做？</strong></p>
<p>如果坐在驾驶座上的是你，你可能会说，“我会先松开油门，轻踩刹车。”</p>
<p>从当前的状态到动作的选择，这中间的决策规则就是策略。轻踩刹车是这一次的动作，而在什么情况下轻踩、什么情况下重踩、什么时候松开刹车，这一整套选择动作的规则才是我们最终想让智能体学会的东西。</p>
<p><strong>2. Value Function（价值函数）——
这样做，长远来看有多好？</strong></p>
<p>假设现在轻踩刹车会因为减速而被扣一分，保持速度却暂时不扣分。我们就应该保持速度吗？</p>
<p>如果再等一秒就不得不急刹车，甚至可能追尾，那么眼前省下的这一分，代价可能相当大。Reward
告诉我们这一步得了多少分，Value 则把后面可能发生的事情也考虑了进来。</p>
<p>这里还可以细分出两个问题。</p>
<ul>
<li><strong>状态价值
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>V</mi><mi>π</mi></msup><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">V^\pi(s)</annotation></semantics></math></strong>。我现在处于这个局面，接下来一直按照策略
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>π</mi><annotation encoding="application/x-tex">\pi</annotation></semantics></math>
开车，预期能获得多少累计回报？</li>
<li><strong>动作价值
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>Q</mi><mi>π</mi></msup><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">Q^\pi(s,a)</annotation></semantics></math></strong>。我现在先轻踩一下刹车，之后再按照策略
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>π</mi><annotation encoding="application/x-tex">\pi</annotation></semantics></math>
开车，预期能获得多少累计回报？</li>
</ul>
<p>把第二个问题里的“轻踩刹车”换成“保持速度”，我们就有了一个比较这两个动作的办法。</p>
<p><strong>3. Model（环境模型）——
如果我这样做，接下来会发生什么？</strong></p>
<p>你在踩刹车之前，可能已经在心里推演了一遍，“如果我只松油门，照现在这个速度，一秒后还剩多少车距？如果再轻踩一下刹车呢？”</p>
<p>假如智能体也能在真正执行动作之前，预测接下来可能出现的状态和奖励，它就可以借助这个模型，提前比较几种不同的做法。模型可以由我们提供，也可以由智能体从过去的驾驶经验中学出来。</p>
<details>
<summary>
展开公式 · Policy、Value Function 和 Model 分别描述什么？
</summary>
<p>在离散动作空间中，随机策略给出选择各个动作的概率</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><mo>Pr</mo><mrow><mo stretchy="true" form="prefix">(</mo><msub><mi>A</mi><mi>t</mi></msub><mo>=</mo><mi>a</mi><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo stretchy="true" form="postfix">)</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
\pi(a\mid s)=\Pr(A_t=a\mid S_t=s).
</annotation></semantics></math></p>
<p>把从当前开始的折扣累计回报记作
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>G</mi><mi>t</mi></msub><mo>=</mo><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>+</mo><mi>γ</mi><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>2</mn></mrow></msub><mo>+</mo><msup><mi>γ</mi><mn>2</mn></msup><msub><mi>R</mi><mrow><mi>t</mi><mo>+</mo><mn>3</mn></mrow></msub><mo>+</mo><mi>⋯</mi></mrow><annotation encoding="application/x-tex">G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots</annotation></semantics></math>，其中
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>γ</mi><annotation encoding="application/x-tex">\gamma</annotation></semantics></math>
是折扣因子。两种价值函数分别为</p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>V</mi><mi>π</mi></msup><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><msub><mi>𝔼</mi><mi>π</mi></msub><mrow><mo stretchy="true" form="prefix">[</mo><msub><mi>G</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo stretchy="true" form="postfix">]</mo></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s],
</annotation></semantics></math></p>
<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>Q</mi><mi>π</mi></msup><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow><mo>=</mo><msub><mi>𝔼</mi><mi>π</mi></msub><mrow><mo stretchy="true" form="prefix">[</mo><msub><mi>G</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo>,</mo><msub><mi>A</mi><mi>t</mi></msub><mo>=</mo><mi>a</mi><mo stretchy="true" form="postfix">]</mo></mrow><mi>.</mi></mrow><annotation encoding="application/x-tex">
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
</annotation></semantics></math></p>
<p>环境模型可以用上一节的
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mi>′</mi><mo>,</mo><mi>r</mi><mo>∣</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">p(s&#39;,r\mid s,a)</annotation></semantics></math>
表示。如果这个分布未知，我们也可以从交互数据中学习一个近似模型
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover><mi>p</mi><mo accent="true">̂</mo></mover><mrow><mo stretchy="true" form="prefix">(</mo><mi>s</mi><mi>′</mi><mo>,</mo><mi>r</mi><mo>∣</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo stretchy="true" form="postfix">)</mo></mrow></mrow><annotation encoding="application/x-tex">\hat p(s&#39;,r\mid s,a)</annotation></semantics></math>。</p>
</details>
<p>那么，为了得到一个好的策略，我们需要把这三样东西全部学一遍吗？</p>
<p>不妨先把问题简化一下。假设你面前摆着几台老虎机，每次选一台，拉一下拉杆，就能看到这一次的奖励。每台机器的奖励分布固定，今天选了哪台也不会改变下一次各台机器的奖励分布。这样一来，我们就可以暂时放下对车距、速度这些状态变化的预测，专心研究一件事，<strong>下一次该选哪台？</strong></p>
<p>一种想法是，先估计每台机器平均能赢多少钱，再据此做选择。另一种想法是，直接调整自己对每台机器的偏好，让自己以后更有可能选中表现好的机器。</p>
<figure>
<img src="rl-flow.webp" alt="Value-Based vs Policy-Based" />
<figcaption aria-hidden="true">Value-Based vs Policy-Based</figcaption>
</figure>
<p>图中两条虚线指向后面会讲到的算法。下一节，我们就从这个最简单的例子，也就是多臂老虎机（Multi-Armed
Bandit）开始，看看这两种想法究竟怎么实现。</p>
</body></html>
