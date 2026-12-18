# Rust 九宫幻卡求解器

`triad` 根据两副自定义牌组和最多四条规则，计算推荐落子以及我方胜、平、负概率。`triad-solver` 也可作为 Rust 库使用，入口为 `triad_solver::solve(&request)`。

## 运行

```sh
cargo run --release --bin triad -- solve examples/full.json
cargo run --release --bin triad -- solve - < examples/full.json
```

每张卡用五个整数 `[上, 右, 下, 左, 类型]` 表示，例如 `[1, 4, 10, 6, 2]`。四边点数为 `1` 至 `10`，用 `10` 表示 A。类型编号为 `0` 至 `65535`，`0` 表示无类型，相同的正整数表示同一类型。手牌、卡池、选拔卡牌和先验候选都使用这个格式。

牌组按手牌顺序列出五张，点数相同的卡可以占用不同槽位。落子 `{"slot":2,"cell":5}` 表示在中心格落下第二张牌。槽位从 1 起算，格子按行从左到右编号 1 至 9。

## 对局输入

| 字段 | 取值和用途 |
| --- | --- |
| `phase` | `pregame` 为默认值。`position` 接受当前对局的已定规则、初始牌组、已知先手和 `moves` 落子历史。 |
| `first` | `me`、`opponent` 或 `random`。默认各半随机先手。残局必须填写已知先手。 |
| `policy` | `random` 均匀抽合法落子。`greedy` 选当前翻牌最多的落子，并列时按槽位和格子编号。`optimal` 优先最大化对手自己的胜率，之后比较平局率。 |
| `information` | `full` 使用双方完整牌组。`observed` 按每一方实际看见的资料选择走法。 |
| `rules` | 规则标识的数组，最多四项。 |
| `revealed` | 实战残局用 `{"me":[1,2,3],"opponent":[1,2,3]}` 表示各自向对方公开过的槽位。 |
| `forced_slot` | 混乱下当前回合的已指定槽位。缺省时按剩余手牌计算随机指定牌。 |

实战视角可输入 `priors.me` 和 `priors.opponent`。每项可用 `{"source":"candidates","decks":[{"cards":[…],"weight":2}]}` 指定带权候选牌组，或用 `{"source":"pool","cards":[…]}` 指定无放回抽取的卡池。`{"source":"random"}` 按每边独立均匀的 `1–10` 生成未知无类型牌，也是默认先验。已知牌面用于筛选候选。省略 `opponent` 时，用五槽位的 `known_opponent` 填入已公开或已打出的牌，未知槽位填 `null`。每盘评估会从先验补齐未知手牌。提供完整真实牌组时，胜率按该牌组评估，实战策略仍按各自能看到的信息落子。若模拟中后续揭晓的牌超出候选范围，策略会用默认随机先验补齐余下的暗牌。

## 特殊规则

| 规则标识 | 规则 |
| --- | --- |
| `all_open`、`three_open` | 全公开、三张公开 |
| `same`、`plus`、`reverse`、`fallen_ace` | 同数、加算、逆转、王牌杀手 |
| `ascension`、`descension` | 同类强化、同类弱化 |
| `order`、`chaos` | 秩序、混乱 |
| `random`、`swap`、`draft`、`roulette` | 随机、交换、选拔、天选 |
| `sudden_death` | 不胜不休 |

- 赛前的 `random` 从 `pools.me` 和 `pools.opponent` 各抽五张，按抽取顺序形成手牌。`swap` 从每方等概率选一个槽位互换。
- `draft.me` 和 `draft.opponent` 各有 `offers` 和可选 `choices`。`offers` 包含三组，每组三个选项，每个选项分别有两张、两张、一张卡。`choices` 是已锁定的选项编号，余下选项可以求解。已完成随机、选拔或交换时，可用 `position` 直接输入实际开局手牌。
- 天选可用 `roulette` 输入 `[{"rule":"same","weight":2},{"rule":"plus","weight":1}]`。默认对具备所需输入的可用规则等权抽取。互斥组合赛前平分选择机会，自定义对局也将随机和选拔视为互斥。
- 不胜不休最多六盘。重赛轮换先手，按终盘控制方收回牌，以棋盘行序填充新手牌，再加上未落牌。终局总是把后手未落的第十张牌计分。王牌杀手在直接落牌时增加捕获条件，连携沿用普通边值比较和逆转。

官方规则资料及有取舍的边界场景见 [FFXIV 九宫幻卡](https://na.finalfantasyxiv.com/lodestone/playguide/contentsguide/goldsaucer/tripletriad/) 和 [选拔说明](https://na.finalfantasyxiv.com/lodestone/topics/detail/230f6e0af3536f9a40654d783c8c2f1094131070)。

## 求解结果

`outcome` 给出 `win`、`draw`、`loss`。`analysis` 可包含当前推荐、各候选落子的概率、确定性对弈序列、随机先手或混乱指定牌条件，以及选拔建议。赛前随机组牌、交换或天选产生多组牌面时，整体胜率覆盖这些开局。结果揭晓后用 `position` 求具体落子。

- `exact` 提供精确分数。确定性最优对局使用 Alpha-Beta，普通随机对局使用整数路径计数，其他可枚举机会事件使用有理数。搜索使用紧凑状态键、翻牌优先的分支排序和限容量置换表。
- `estimated` 提供基于可见信息的蒙特卡洛估计、样本数以及各概率的 95% Wilson 区间。区间描述当前评估策略的抽样误差。复杂对局中的 `optimal` 表示预算内的近似策略。
- `options` 可设置 `mode`、`node_limit`、`cache_limit`、`iterations`、`samples` 和 `seed`。默认 `auto` 先尝试精确搜索，节点预算为 2500 万。`mode: "exact"` 在预算或信息条件无法完整求解时返回 `incomplete`，CLI 退出码为 3。输入错误的退出码为 2。

```sh
cargo test --workspace
cargo clippy --all-targets --workspace -- -D warnings
cargo test --release --workspace -- --ignored --nocapture
```

## 神经网络训练与推理

`triad-ml` 在 Rust 模拟器上提供 ResMLP 落子模型和 DeepSets + ResMLP 卡组模型。完整信息落子用 PUCT，暗牌局用公共信念和 CFR-D。环境由 uv 锁定。CPU 和 CUDA 两个依赖组各自安装，使用相同的 FP32 ONNX 文件。

```sh
uv sync --locked --extra cpu
uv run --no-sync triad-ml train --preset smoke --device cpu --output runs/smoke

UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --locked --extra cuda
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train \
  --preset reference --device cuda:0 --output runs/reference
```

参考配置使用 4,096 条精确落子标签、256 条精确开局标签和 3 轮各 200 场混合训练。赛前规则和盘内胜负由同一 Rust 模拟器执行。训练默认按整场分配 30% 最优、30% 当前模型自博弈、15% 历史模型、15% 扰动最优、10% 均匀随机，可用 `--mix` 覆盖。扰动组每场抽一次 ε，在每步以 ε 概率均匀选合法落子，可用 `--epsilon-range MIN MAX` 设置范围。暗牌最优组是信息公平的高预算近似搜索。明牌最优组超出精确预算时由监督模型搜索接替，评估报告统计这两种情况。

输出目录包含 `supervised.pt`、每轮冻结检查点、`final.pt`、`move.onnx`、`deck.onnx`、`manifest.json` 和 `report.json`。同一目录使用同一配置重跑时按已完成的阶段续跑。留出指标来自独立生成的合成牌组。要测试推理，用已产生的模型目录替换下面的路径。

续训可用 `--augment-moves 2` 为每条符合条件的落子数据额外生成两条旋转或镜像数据。`--rollout-search-multiplier` 只提高训练对局的 PUCT 与 CFR 预算，留出评估仍用原预算。

`--win-preference 0.10` 保留现有的胜、平、负 `+1、0、−1` 及搜索回传规则。当候选动作的估计期望分距最高分不超过 0.10 时，可优先采用估计胜率更高的走法。`--win-preference 0` 只在期望分相同的候选间发挥作用。PUCT 与 ReBeL 共用这个根节点选择规则。训练保存的偏好也会被 `recommend` 读取。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train \
  --initialize-from runs/reference-round13-distilled-value-anchor \
  --output runs/reference-win-preference --seed 20261201 \
  --rounds 2 --games 200 --rollout-search-multiplier 3 \
  --augment-moves 1 --win-preference 0.10 --device cuda:0
```

`evaluate-strict` 在同一参考对手上单独评估以获胜概率为目标的搜索。均匀随机对手和冻结监督模型各占一半，平局计入总局数。明牌搜索用固定的混合对手模型估计回复。暗牌仍使用 ReBeL，只有公共信念剩下唯一候选世界时才使用明牌搜索。报告保存在所选运行目录的 `strict-report.json`，和默认搜索的 `report.json` 分开。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml evaluate-strict \
  --run runs/reference-round6 --device cuda:0 --workers 4
```

加上 `--learner-search rebel` 可在同一基准中让学习方的明牌和暗牌都走 ReBeL。原评估对手保持原策略，结果另存为 `all-rebel-report.json`。

`--learner-search network` 让学习方直接取策略头打分最高的合法动作，暗牌按确定性策略更新公共信念。结果另存为 `network-argmax-report.json`。

`distill` 用搜索策略监督网络直选。教师和原模型各走一半采样对局，每个学习方回合记录同一局面的教师策略。训练对合法动作计算策略交叉熵，并提高原模型直选与教师分歧较大时的样本权重。冻结初始模型的胜平负预测用于约束价值漂移。训练、验证和新增对局评估使用各自的种子。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml distill \
  --source runs/reference-round13 --output runs/reference-round13-distilled \
  --rollout-device cuda:0 --rollout-device cuda:1 --workers 20
```

蒸馏目录保留新权重、ONNX 和 `distillation-report.json`。报告包含训练前后在原参考对局与新增对局中的直选胜率，以及新权重配合搜索的参考胜率。再次使用同一训练数据配置时可复用已保存的教师策略。

### 风险偏好与继续搜索专家训练

`recommend` 接受 `--risk-alpha`，也可在请求中设置 `risk_alpha`。搜索按当前玩家的 `P(胜) + α × P(平)` 评估。α 在 0 到 1 之间，默认 0.5。α=0 只计胜局，α=1 给胜局和平局同分。明牌使用 PUCT，暗牌使用 ReBeL。`--direct` 使用风险条件模型对当前局面的合法动作直选。输出的 `outcome` 仍包含完整的胜平负，`expected_score` 按指定 α 计算。

```sh
uv run --no-sync triad-ml recommend examples/full.json \
  --models runs/reference-risk-expert --risk-alpha 0.25
uv run --no-sync triad-ml recommend examples/observed-position.json \
  --models runs/reference-risk-expert --risk-alpha 0.75 --direct
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train-risk \
  --source runs/reference-deck-calibrated --output runs/reference-risk-expert \
  --device cuda:0
```

`train-risk` 在同一局面为多个 α 生成专家目标。PUCT 保留原树继续模拟，ReBeL 保留原子局和遗憾值继续迭代。训练蒸馏合法动作策略、局面胜平负和搜索访问过的逐动作胜平负，并复用上一轮样本。验证和测试沿用冻结的源模型作搜索先验。新版落子 ONNX 增加批量输入 `risk_alpha`，形状为 `[batch, 1]`。旧版 ONNX 仍可用于带风险偏好的搜索。训练、独立测试和导出检查记录在 `risk-training-report.json`。

### 提高网络直选胜率

`train-direct-win` 在网络自己走到的局面上采集严格胜局目标的专家纠错，保留多 α 回放和胜平负监督。落子头把牌槽、格位和单次放置的翻牌与暴露边特征一起编码。选模和最终测试使用独立种子，两者都按合法动作最高分直选，并配对评估固定的随机对手和历史搜索对手。胜率以全部对局为分母。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train-direct-win \
  --source runs/reference-risk-expert --output runs/reference-direct-win \
  --device cuda:0
uv run --no-sync triad-ml recommend examples/full.json \
  --models runs/reference-direct-win --risk-alpha 0.5 --direct
```

`direct-win-report.json` 记录两版模型在同一批测试对局中的胜平负，以及新增和丢失的胜局。

继续训练时，可用 `--focus-games` 增加暗牌对冻结历史搜索模型的专家对局。专家按公开信念估计该对手的实际策略，残局展开到终局。`--reply-features` 让网络直接使用基于信念的暴露边回吃风险。`--replay-games` 可混入旧专家样本。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train-direct-win \
  --source runs/reference-direct-win --output runs/reference-direct-win-refined \
  --seed 20270711 --rounds 1 --games 1400 --focus-games 700 --replay-games 600 \
  --reply-features --score-weight 0.55 --score-tolerance 0.012 \
  --lr 0.00032 --epochs 10 --selection-games 720 --test-games 2000
```

### 定时自我对弈

`self-play` 让当前冠军双边对弈。明牌由 PUCT、暗牌残局由 ReBeL 提供逐动作胜平负估计。只有继续搜索仍支持的胜率优势才覆盖直选动作。训练结合实战终局、历史专家样本和固定起点的多风险偏好回放。传入 `--value-only` 可冻结共享表示和策略参数，只更新局面与逐动作的胜平负预测头。逐动作胜平负仍参与带风险偏好的落子评分。

每轮保存对局、候选检查点和配对直选评估。晋升要求候选在同一批对局中显著优于当前冠军，并通过固定起点的总体及暗牌胜率检查。传入 `--readiness-games` 会在训练后用两个独立种子验收，要求总体直选胜率显著提升、暗牌和暗牌对历史对手的胜率差单侧 95% 下界均达到 −2 个百分点。验收未通过时，导出的 `final.pt` 和 ONNX 使用起始检查点。该评估使用等比例随机对手和固定历史搜索对手，所有对局均计入分母。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml self-play \
  --source runs/reference-direct-win-tactical-value --output runs/selfplay-pilot \
  --seconds 720 --rounds 1 --games 960 --arena-games 2400 --readiness-games 8000 \
  --device cuda:0 --value-only --lr 0.00018
jq 'del(.rounds)' runs/selfplay-pilot/progress.json
jq '.ready, .tests' runs/selfplay-pilot/readiness.json
```

```sh
uv run --no-sync triad-ml recommend examples/full.json --models runs/reference
uv run --no-sync triad-ml recommend examples/observed-position.json --models runs/reference
uv run --no-sync triad-ml rank-decks examples/pregame-draft.json --models runs/reference
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml rank-decks \
  examples/full.json --models runs/reference --device cuda:0
```

### 独立训练卡组评估模型

`train-decks` 从已有运行加载权重并冻结落子模型。在固定对手、规则和先后手的条件下，训练同时拟合胜平负分布以及候选间按 `P(胜) + 0.5 × P(平)` 排出的顺序。新版 DeepSets + ResMLP 还编码每张牌对对手卡牌的方向攻防关系。明牌标签来自 Rust 精确求解，暗牌标签来自共享有限先验上的冻结 ReBeL 对局。训练、选轮、校准和测试使用独立种子。暗牌可在校准集上独立修正胜平负概率。

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync triad-ml train-decks \
  --source runs/reference-win-preference-control --output runs/reference-deck-calibrated \
  --device cuda:0
uv run --no-sync triad-ml rank-decks examples/pregame-draft.json \
  --models runs/reference-deck-calibrated
```

输出目录包含开局标签、`final.pt` 和 CPU/CUDA 共用的 ONNX。报告 `deck-training-report.json` 分别记录明牌精确测试和暗牌对局测试的 WDL 误差、候选排序和先后手结果。可用 `--observed-groups 0` 仅用明牌精确标签训练。

库入口为 `triad_ml.play.recommend(request, evaluate, …)` 和 `triad_ml.decks.rank_decks(request, evaluate, …)`。可用 `triad_ml.cli.OnnxEvaluator` 包装 `triad_ml.onnx_backend.OnnxModels`，向落子接口传入包装器，向卡组接口传入包装器的 `decks` 方法。落子格子和槽位继续从 1 编号。暗牌残局的 `moves` 是按时间排列的公开落子，`known_opponent` 包含已亮出的牌。可用 `worlds` 提供联合先验，每条含 `me`、`opponent` 和可选 `weight`。默认随机先验和卡池使用有限粒子。响应报告公共支持规模、重建与私有条件搜索。复杂暗牌残局的先验和有限搜索预算会影响估计。

### 对手可缺省的先后手卡组评估

`rank-decks` 接受单副 `me`，也可以用 `me_candidates` 传入多个 `{"id":"a","cards":[…]}`。每副牌都会返回 `going_first` 与 `going_second` 下的 `win`、`draw`、`loss`。两种角色共用对手和赛前随机样本。排序按 `win + 0.5 * draw`。默认 `information: "observed"`，也可显式设为 `full`。

- 省略对手输入可直接评估。卡池、选拔和默认随机先验会按规则补齐对手。
- 完整对手手牌用 `opponent`。部分已知手牌用五槽位的 `known_opponent`，未知填 `null`。
- `opponent_candidates` 可同时包含完整和部分牌组，为每条提供五槽位 `cards` 和可选正数 `weight`。全 `null` 候选把该条权重交给基础先验。已知槽位和候选必须相容，补全可用 `priors.opponent` 自定义。
- 随机组牌会从 `pools.me` 抽取我方开局，同一卡池下不同的预提交我方牌组可能得到相同结果。固定牌序在秩序规则下有意义。选拔从可用选项推导牌组，响应同时返回当前组的先手和后手推荐。

例如，只知道对手第一槽牌时可以这样调用：

```sh
uv run --no-sync triad-ml rank-decks - --models runs/reference --samples 64 <<'JSON'
{
  "me": [[9,5,3,6,1],[4,8,6,5,1],[7,3,8,3,0],[5,4,6,9,2],[6,4,7,6,0]],
  "known_opponent": [[7,5,6,4,0],null,null,null,null],
  "rules": ["same"]
}
JSON
```
