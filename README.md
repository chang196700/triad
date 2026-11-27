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
