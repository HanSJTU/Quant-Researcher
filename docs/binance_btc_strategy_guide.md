# 使用 ai-quant-lab 研究币安 BTC 量化策略 — 完整指南

## 一、项目概述与核心设计理念

### 1.1 项目本质

**ai-quant-lab** 是一个由 AI 驱动的量化策略研究引擎。核心思路是：**Anthropic Claude LLM 自动生成交易策略假设，系统通过三道验证关卡杀死坏的策略，只保留经得起统计检验的幸存者。**

这不是一个"帮你想策略"的工具，而是一个"帮你筛掉垃圾策略"的工具。设计者认为：用 Claude 一天生成一千个策略很便宜（~$10），但验证每个策略是否真的有效才是真正的瓶颈。

### 1.2 核心设计理念

> **Generation is cheap. Validation is expensive.**
> 生成是便宜的，验证是昂贵的。

这个理念贯穿了整个架构：

1. **不对称预算**：LLM 调用（生成）很便宜 → 大量生成 → 严格验证 → 少数幸存
2. **三道硬关卡**：每个策略必须通过 Critic → Deflated Sharpe → Correlation 三道门，没有覆盖
3. **诚实试次计数器**：SQLite 数据库记录每一个试过的策略，DSR 关卡用这个真实计数来做多重检验惩罚
4. **沙箱执行**：策略代码在受限命名空间中运行，防止意外伤害
5. **对抗式审查**：CriticAgent 被提示为"假设假设是错误的，解释为什么"，而不是"帮忙改进"

### 1.3 与同类项目的差异化

| 特性 | ai-quant-lab | TradingAgents | AgentQuant | QuantEvolve |
|------|-------------|---------------|------------|-------------|
| Deflated Sharpe硬门 | ✅ | ❌ | ❌ | ❌ |
| Purged CV/组合式CV | ✅ | ❌ | ❌ | ❌ |
| 泄漏检测 | ✅ | ❌ | ❌ | ❌ |
| 前进验证 | ✅ | ❌ | ❌ | ✅ Basic |
| 对抗Critic | ✅ 6种市场模板 | ❌ | ✅ Reflect | ❌ |
| 依赖数 | 5个 | 15+ | 10+ | 10+ |
| 代码量 | ~5000行 | ~5000+ | ~3000+ | ~2000+ |

---

## 二、架构详解

### 2.1 模块结构

```
ai_quant_lab/
├── config.py              Pydantic设置，从环境变量加载
├── run.py                 CLI入口
├── backtest/
│   ├── engine.py          向量化回测引擎（核心：lagged position × returns）
│   ├── costs.py           交易成本模型（默认8bps，含spread/佣金/slippage）
│   ├── bar_engine.py      时间周期元数据（1d/1h/5m/1m + 年化因子）
│   └── event_driven.py    事件驱动回测引擎
├── features/
│   ├── library.py         内置因子库（momentum, zscore, volatility, OHLCV特征）
│   ├── pipeline.py        可组合特征管道（含自动泄漏审计）
│   ├── leakage_detector.py 泄漏检测（结构式+相关性式）
│   ├── labels.py          标签生成
│   └── cross_sectional.py 截面特征
├── validation/
│   ├── deflated_sharpe.py  DSR实现（Bailey & López de Prado, 2014）
│   ├── walk_forward.py     前进验证（rolling/expanding + purge）
│   ├── purged_cv.py        组合式Purged CV
│   └── diagnostics.py     诊断工具
├── agents/
│   ├── base.py             Claude SDK封装（retry + prompt caching + JSON提取）
│   ├── hypothesis.py       HypothesisAgent：生成策略假设
│   ├── critic.py           CriticAgent：对抗式审查（含crypto专用检查模板）
│   ├── code.py             CodeAgent：将假设翻译为Python代码
│   ├── risk.py             RiskAgent：仓位风控检查
│   └── memory.py           ResearchMemory：SQLite持久化记录
├── orchestrator/
│   ├── loop.py             研究循环主逻辑
│   ├── gates.py            三道关卡实现
│   └── sandbox.py          策略执行沙箱
└── production/
    ├── paper_trading.py    模拟交易诊断
    ├── kill_switch.py      熔断开关（drawdown/daily loss/Sharpe collapse）
    ├── monitoring.py       监控
    └── audit_log.py        审计日志
```

### 2.2 核心工作流 — 研究循环

每次迭代的完整流程：

```
┌──────────────────────────────────────────────────────────────┐
│                      研究循环 (一次迭代)                       │
│                                                              │
│  Step 1: HypothesisAgent.propose()                           │
│          输入: market_description + prior_trials_summary     │
│          输出: StrategyHypothesis (JSON格式)                  │
│          成本: 1次Claude调用                                  │
│                                                              │
│  Step 2: CriticAgent.review()                                │
│          输入: StrategyHypothesis                             │
│          审查: crypto专用失败模式模板                          │
│          输出: pass/kill + reasoning                         │
│          成本: 1次Claude调用                                  │
│              │                                               │
│     ┌────────┴────────┐                                      │
│     │ kill            │ pass                                 │
│     ▼                 ▼                                      │
│  记录为rejected →  Step 3: CodeAgent.render()                │
│  跳转到下一轮                 输入: StrategyHypothesis        │
│                              输出: strategy(price_data)代码   │
│                              成本: 1次Claude调用              │
│                                  │                           │
│                                  ▼                           │
│                     Step 4: 沙箱执行                          │
│                              run_strategy(code, price_data)   │
│                              输出: positions Series           │
│                                                              │
│                     Step 5: vectorized_backtest()             │
│                              positions.shift(1) * returns    │
│                              减去交易成本                     │
│                              输出: metrics (Sharpe等)         │
│                                                              │
│                     Step 6: evaluate_gates()                  │
│                              三道关卡:                        │
│                              1. Critic (已过)                 │
│                              2. Deflated Sharpe (p<0.05)     │
│                              3. 相关性 (|corr|<0.6)           │
│                              4. PCA浓度 (<0.5)               │
│                                                              │
│                     Step 7: memory.record()                   │
│                              记录到SQLite                     │
└──────────────────────────────────────────────────────────────┘
```

### 2.3 三道关卡详解

#### 关卡1: Critic 审查
- **时间**：在回测之前
- **成本**：1次LLM调用
- **判断标准**：对抗式审查，找出显而易见的缺陷
- **crypto 专用模板** 检查以下7种失败模式：
  1. 跨交易所时间戳不一致导致的隐式前视
  2. 生存者偏差（死掉的token/exchange/chain）
  3. 资金费率翻转导致永续合约carry策略爆仓
  4. 单一交易所流动性在剧烈波动中不可用（Binance/FTX式）
  5. 忽略资金费率和gas/提款费的成本
  6. 杠杆级联（LUNA/3AC）不会出现在干净的K线数据中
  7. 稳定币脱锚被视为"可交易"时实际执行已暂停

#### 关卡2: Deflated Sharpe Ratio
- **核心算法**：Bailey & López de Prado (2014)
- **公式**：`DSR = P(true Sharpe > 0 | 在N次试验中观察到当前Sharpe)`
- **关键参数**：`n_trials` 来自 ResearchMemory 的真实计数
- **默认阈值**：p-value < 0.05
- **不可覆盖**：代码中明确"no override"

#### 关卡3: 相关性检查
- **检查项**：新策略与已有幸存策略收益率的 |correlation| < 0.6
- **额外检查**：PCA浓度分数 < 0.5（防止pairwise corr漏掉的隐蔽重复）

---

## 三、币安 BTC 量化策略研究方案

### 3.1 数据层面

#### 3.1.1 项目对数据的要求

`run.py` 的 `_load_prices` 函数要求 CSV 文件至少有：
- 一个日期列（默认列名：`date`）
- 一个收盘价列（默认列名：`close`）

代码会自动读取CSV，将日期列转为 datetime，设为 index，取 close 列作为 `pd.Series`。

**重要限制**：项目目前只使用 `close` 列做回测。OHLCV 全量数据仅在 `features/library.py` 中某些高级特征函数中用到（如 `range_pct` 需要 high/low/close，`garman_klass_volatility` 需要 open/high/low/close，`vwap_deviation` 需要 close/volume）。

#### 3.1.2 获取币安K线数据的方法

**方案A：使用 python-ccxt 直接拉取（推荐）**

```python
import ccxt
import pandas as pd

# 获取币安1h K线
exchange = ccxt.binance()
symbol = 'BTC/USDT'
timeframe = '1h'   # 支持: 1m, 5m, 15m, 30m, 1h, 4h, 1d
limit = 1000       # 每次最多1000根

# 获取所有可用数据（循环拉取）
all_ohlcv = []
since = exchange.parse8601('2024-01-01T00:00:00Z')
while True:
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
    if len(ohlcv) == 0:
        break
    all_ohlcv.extend(ohlcv)
    since = ohlcv[-1][0] + 1
    # 币安限制: 每分钟1200次请求，够了

# 转换为DataFrame
df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
df = df.set_index('date')
df.to_csv('btc_usdt_1h.csv', columns=['close'])  # 仅保存close列

# 或者保存全量OHLCV用于高级特征
df.to_csv('btc_usdt_1h_ohlcv.csv')
```

**方案B：从文件加载已有的CSV数据**
```bash
# 币安官方提供历史数据下载: https://data.binance.vision/
# 格式示例: BTCUSDT-1h-2024-01.zip
```

#### 3.1.3 数据注意事项

| 注意点 | 说明 |
|--------|------|
| 日期格式 | CSV中的日期列需要能被 `pd.to_datetime()` 解析 |
| 时区处理 | 币安时间戳是UTC，建议统一用UTC |
| 缺失值 | 加密市场24/7交易，理论上无缺口，但偶有数据丢失 |
| 数据量 | 建议至少3年数据（~26,280根1h K线，~1,095根日K线） |
| 训练/测试拆分 | 项目使用全部数据做回测，但DSR已经多重检验惩罚 |

### 3.2 配置层面

#### 3.2.1 核心参数建议

| 参数 | 默认值 | BTC建议值 | 原因 |
|------|--------|-----------|------|
| `--market-type` | `generic` | **`crypto`** | 选择CriticAgent的crypto失败模式模板 |
| `--annualization` | 252 | **365** (日线) / **8760** (1h) | 加密市场全年无休 |
| `--cost-bps` | 8.0 | **10~15** | BTC在Binance的taker费0.075% + slippage，现货约7.5bps，永续合约要考虑资金费率 |
| `--iterations` | 50 | **50~200** | 根据你的API预算调整 |
| `--target` | 3 | **3~5** | 保留3-5个低相关策略组成投资组合 |
| `--max-llm-calls` | 200 | 200~500 | 防止API费用失控 |
| `--dsr-pvalue-max` | 0.05 | **0.01** (更严格) | 加密市场噪声更大，提高标准 |
| `--max-correlation` | 0.6 | **0.5** (更严格) | 加密策略更容易趋同 |

#### 3.2.2 关于 `--cost-bps` 的详细建议

在币安交易BTC的实际成本构成：

| 成本类型 | 现货 | 永续合约 | 说明 |
|---------|------|---------|------|
| Taker手续费 | 7.5 bps (0.075%) | 5~7.5 bps | VIP等级越低越贵 |
| Maker手续费 | 3.0 bps (0.03%) | 2~3 bps | 挂单成交 |
| 滑点 (slippage) | 3~10 bps | 5~20 bps | 取决于流动性和订单大小 |
| 资金费率 | 0~10 bps/天 | 持续 | 永续合约特有，每8小时结算 |
| 总计建议 | **10~12 bps** | **15~25 bps** | 包含隐性成本 |

**建议**：现货策略用 `--cost-bps 10`，永续合约策略用 `--cost-bps 15`。

#### 3.2.3 完整运行命令示例

**日线BTC策略研究：**
```bash
ANTHROPIC_API_KEY=sk-ant-... \
AI_QUANT_LAB_MODEL=claude-sonnet-4-6 \
python -m ai_quant_lab.run \
  --csv btc_usdt_daily.csv \
  --market-type crypto \
  --annualization 365 \
  --cost-bps 10 \
  --iterations 100 \
  --target 3 \
  --market-description "Daily bars on BTC/USDT spot market on Binance. 24/7 trading, highly volatile with fat tails, periodic funding rate resets every 8 hours on perpetuals, exchange-level liquidity gaps during flash crashes, leverage cascades and liquidation cascades common. The market is regime-switching between high-volatility trending periods and low-volatility mean-reverting range-bound periods. Large institutional flows (ETF-related, MicroStrategy) create persistent directional moves. Weekend and holiday volumes are lower but still significant."
```

**1小时线BTC策略研究（需要修改 `bar_engine.py` 或直接设annualization）：**
```bash
ANTHROPIC_API_KEY=sk-ant-... \
python -m ai_quant_lab.run \
  --csv btc_usdt_1h.csv \
  --market-type crypto \
  --annualization 8760 \   # 365天 × 24小时
  --cost-bps 10 \
  --iterations 100 \
  --target 3 \
  --market-description "1-hour bars on BTC/USDT spot on Binance. 24/7 market, higher noise-to-signal ratio than daily bars, intraday mean reversion patterns, volume clustering around Asian/European/US session overlaps, large order-book imbalances detectable at 1-hour resolution. Transaction costs are significant for high-frequency signals."
```

### 3.3 Agent 层面

#### 3.3.1 HypothesisAgent 的 Prompt 分析

当前 `SYSTEM_PROMPT`（在 `agents/hypothesis.py` 中）是通用模板，包含：

```
Rules:
1. Never propose a strategy that requires data you don't have (no fundamentals, no alt data, no news). Only OHLCV.
2. Be specific. "Buy when momentum is strong" is rejected. "Long when 21-day
   return is in the top decile of trailing 252-day distribution" is acceptable.
3. State the expected Sharpe range based on academic literature, honestly.
4. Cite the regime where you expect this to work and the regime where it will fail.
```

**关键发现**：HypothesisAgent 的提示中**没有**包含加密货币特有的市场微观结构知识。系统提示只说了"Only OHLCV"而没有说资金费率、永续合约基差、矿工行为、交易所的wallet流量等加密特有信号。

**但是**：这部分可以通过 `--market-description` 参数弥补！当你在 CLI 的 `--market-description` 中提供详细的BTC市场描述时，HypothesisAgent 会看到这段文字并生成更相关的策略。

**建议修改 HypothesisAgent 的系统提示**（可选增强）：

在 `agents/hypothesis.py` 的 `SYSTEM_PROMPT` 中添加这些加密特定规则：

```python
SYSTEM_PROMPT = """You are a quantitative researcher proposing trading strategies.

Your job is NOT to be creative. Your job is to propose strategies grounded in
known market microstructure: momentum, mean reversion, volatility carry, term
structure, cross-sectional dispersion. You may combine these.

For CRYPTO markets specifically, consider:
- Funding rate dynamics (perpetual swap funding flips)
- Exchange inflow/outflow as volume-based signals
- Bitcoin dominance rotation (BTC dominance → alt season)
- Stablecoin supply ratio as risk-on/risk-off proxy
- Liquidation cascade patterns
- Halving cycle effects on supply schedule
- Session-based patterns (Asian/European/US overlap volume)

Rules:
1. Never propose a strategy that requires data you don't have...
... (rest unchanged)
"""
```

**但注意**：这需要修改项目源码。如果不修改源码，`--market-description` 参数已经足够让 Claude 生成加密相关策略。

#### 3.3.2 CriticAgent 的 Crypto 模板

好消息是：**CriticAgent 已经内置了 crypto 专用的失败模式模板**（在 `agents/critic.py` 的 `_MARKET_SPECIFIC_FAILURES["crypto"]` 中）。当你传递 `--market-type crypto` 时，CriticAgent 会自动使用这个模板来审查策略。

crypto 模板包含7个检查项：
1. 跨交易所时间戳前视
2. 生存者偏差
3. 资金费率翻转风险
4. 单一交易所流动性风险
5. 成本忽略资金费率/提款费
6. 杠杆级联不可见性
7. 稳定币脱锚执行暂停

### 3.4 验证层面 — 加密市场的特殊陷阱

#### 3.4.1 现有验证框架能处理什么

| 风险 | 是否覆盖 | 如何覆盖 |
|------|---------|---------|
| 多重检验偏差 | ✅ | Deflated Sharpe Ratio |
| 前视偏差 | ✅ | Leakage Detector + CodeAgent约束 |
| 幸存者偏差 | ⚠️ 部分 | Critic模板检查，但依赖用户提供无偏数据 |
| 成本过低 | ✅ | cost_bps参数可控 |
| 过拟合 | ✅ | DSR + 相关性检查 |
| 策略同质化 | ✅ | PCA浓度检查 |

#### 3.4.2 现有验证框架**不能**处理什么

| 风险 | 说明 | 是否需要额外验证 |
|------|------|----------------|
| **交易所宕机** | Binance 2023年多次宕机，策略在宕机期间无法执行 | ⚠️ 需要：可以在paper trading中模拟 |
| **资金费率** | 永续合约每8小时资金费率结算，影响持仓成本 | ⚠️ 需要：如果策略用永续合约，cost_bps需要动态调整 |
| **滑点墙** | 订单簿流动性瞬间消失，实际成交价远差于标记价 | ⚠️ 需要：可以通过增加cost_bps近似 |
| **永不收盘** | 24/7交易意味着没有"隔夜"来结算，回测的"日线"边界模糊 | ⚠️ 需要：使用1h数据配合正确的annualization |
| **杠杆清算** | 高杠杆策略的清算螺旋不会出现在现货回测中 | ⚠️ 需要：如果做合约策略，需外部验证 |
| **交易所费率结构** | Maker/Taker/VIP等级影响实际成本 | ⚠️ 建议：根据你的VIP等级调整cost_bps |
| **数据质量** | 不同交易所的K线时间戳不同，撮合引擎有差异 | ⚠️ 需要：使用单一可信数据源（推荐币安官方数据） |

#### 3.4.3 建议的额外验证方案

对于上述未覆盖的风险，建议：

1. **模拟交易所宕机**：在 `paper_trading.py` 中添加随机停市模拟
2. **动态成本模型**：创建自定义 `cost_bps` 函数，在波动率高峰时增加slippage
3. **前进验证**：在跑完CLI的研究循环后，对幸存策略手动运行 `walk_forward_evaluate()`
4. **多时间段验证**：分别测试牛市（2023 Q4）、熊市（2022）、横盘（2024 Q2）的表现
5. **极端情景测试**：模拟LUNA崩盘、FTX暴雷等极端事件的回撤

---

## 四、从0到1操作步骤

### Step 1: 环境准备

```bash
# 克隆项目（如果还没做）
git clone <项目仓库> /home/ubuntu/projects/ai-quant-researcher
cd /home/ubuntu/projects/ai-quant-researcher

# 创建虚拟环境（推荐用uv）
uv python pin 3.11
uv venv
source .venv/bin/activate

# 安装项目
uv pip install -e ".[dev]"

# 验证安装
python -m pytest tests/ -q
# 预期输出: 111 passed
```

### Step 2: 配置 API Key

```bash
# 方式1: 环境变量
export ANTHROPIC_API_KEY=sk-ant-你的key

# 方式2: .env文件
cp .env.example .env
# 编辑 .env 填入 ANTHROPIC_API_KEY
```

### Step 3: 下载币安BTC数据

```bash
# 安装ccxt
pip install ccxt
```

创建数据下载脚本 `download_btc_data.py`：

```python
import ccxt
import pandas as pd

def download_binance_btc(timeframe='1d', output='btc_usdt_daily.csv', years=3):
    exchange = ccxt.binance({'enableRateLimit': True})
    symbol = 'BTC/USDT'
    limit = 1000
    
    # 计算起始时间
    import time
    now = exchange.milliseconds()
    since = now - years * 365 * 24 * 60 * 60 * 1000
    
    all_ohlcv = []
    while since < now:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1
        print(f"Downloaded {len(ohlcv)} bars, last timestamp: {pd.to_datetime(ohlcv[-1][0], unit='ms')}")
    
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.set_index('date')
    
    if timeframe == '1d':
        annualization = 365
    elif timeframe == '1h':
        annualization = 8760
    elif timeframe == '4h':
        annualization = 2190
    
    # 保存全量数据（close列用于回测，OHLCV用于高级特征）
    df.to_csv(output)
    print(f"Saved {len(df)} bars to {output}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    return output, annualization

if __name__ == '__main__':
    import sys
    tf = sys.argv[1] if len(sys.argv) > 1 else '1d'
    out = sys.argv[2] if len(sys.argv) > 2 else f'btc_usdt_{tf}.csv'
    download_binance_btc(timeframe=tf, output=out)
```

运行：
```bash
# 下载3年日线
python download_btc_data.py 1d btc_usdt_daily.csv

# 下载3年1h线（~26,280根K线，大约几分钟）
python download_btc_data.py 1h btc_usdt_1h.csv
```

### Step 4: 先跑非API示例验证

```bash
# 确认回测引擎工作正常
python examples/01_backtest_basics.py

# 确认特征管道工作正常
python examples/02_feature_pipeline.py

# 确认泄漏检测工作正常
python examples/03_leakage_demo.py

# 确认前进验证工作正常
python examples/04_walk_forward.py

# 确认Deflated Sharpe演示工作正常
python examples/05_deflated_sharpe_demo.py
```

### Step 5: 运行研究循环

```bash
# 设置环境变量
export ANTHROPIC_API_KEY=sk-ant-你的key

# 运行BTC日线研究
python -m ai_quant_lab.run \
  --csv btc_usdt_daily.csv \
  --market-type crypto \
  --annualization 365 \
  --cost-bps 10 \
  --iterations 100 \
  --target 3 \
  --market-description "Daily bars on BTC/USDT spot market on Binance. 24/7 market, highly volatile with fat tails. BTC has a 4-year halving cycle affecting supply. The market is regime-switching: trending during accumulation/markup phases, mean-reverting during distribution phases. Institutional flows (ETF, corporate treasuries) create persistent directional pressure. Retail-driven weekend patterns differ from institutional weekday patterns. Volume clusters around US market hours."
```

**关于 `--market-description` 的建议**：写得越具体越好。包含：
- 交易对和交易所（BTC/USDT on Binance）
- 时间周期（Daily/1h/4h）
- 市场微观结构（24/7, 波动率, 成交模式）
- 典型行为模式（趋势跟随/均值回归交替）
- 特殊事件（减半周期、资金费率）
- 参与者结构（散户vs机构）

### Step 6: 解读结果

运行完成后，会输出类似：

```
[run] memory db: /home/ubuntu/projects/ai-quant-researcher/memory.db
[run] series: 1095 bars from 2022-01-01 to 2024-12-31
[run] target survivors: 3  max iterations: 100

[000] propose: btc_momentum_01 — BTC momentum with volatility filter
[000] SR=+0.87 → ACCEPT
[001] propose: btc_mean_rev_01 — BTC mean reversion using RSI
[001] SR=+0.45 → REJECT (deflated_sharpe_pvalue=0.312>=0.05)
[002] propose: btc_vol_carry_01 — BTC volatility carry strategy
[002] SR=+0.93 → ACCEPT
...

[run] artifacts: 100 iterations, 3 accepted
[run] survivors after loop: 3
   btc_momentum_01: SR=+0.87  BTC momentum with volatility filter
   btc_vol_carry_01: SR=+0.93  BTC volatility carry strategy
   btc_breakout_03: SR=+0.72  BTC breakout with volume confirmation
```

**解读关键指标**：

| 指标 | 含义 | 好策略特征 |
|------|------|-----------|
| Sharpe Ratio | 风险调整后收益 | > 0.5 且 DSR p-value < 0.05 |
| Deflated Sharpe | 扣除多重检验后 | 低于原始Sharpe，差距越小越好 |
| Max Drawdown | 最大回撤 | < 30% |
| Annual Turnover | 年化换手率 | 越低越好（交易成本越低） |
| Calmar Ratio | 收益/回撤比 | > 1.0 |
| Hit Rate | 胜率 | > 50% 但也要看盈亏比 |

### Step 7: 进一步验证幸存策略

对通过CLI的幸存策略，建议做额外的前进验证：

```python
from ai_quant_lab.validation.walk_forward import walk_forward_evaluate
from ai_quant_lab.backtest import BacktestConfig
import pandas as pd

# 读取幸存策略的代码
import sqlite3
conn = sqlite3.connect('memory.db')
survivors = pd.read_sql_query(
    "SELECT * FROM trials WHERE accepted=1", conn
)
for _, row in survivors.iterrows():
    print(f"Strategy: {row['hypothesis_text']}")
    print(f"Code: {row['code'][:200]}...")

# 对每个幸存策略做前进验证
# (需要用exec执行code中的strategy函数)
```

### Step 8: 模拟交易（可选）

使用 `examples/08_paper_trading_sim.py` 的方式对幸存策略进行模拟交易：

```python
from ai_quant_lab.production import KillSwitch, LiveDiagnostic
from ai_quant_lab.production.kill_switch import drawdown_trigger, sharpe_collapse_trigger
from ai_quant_lab.backtest import vectorized_backtest, BacktestConfig

# 在数据上做训练/测试拆分
cutoff = int(0.8 * len(btc_data))
train_data = btc_data.iloc[:cutoff]
test_data = btc_data.iloc[cutoff - 252:]  # 带上252天热身窗口

# 对每个幸存策略
diag = LiveDiagnostic(backtest_returns=train_returns, window_days=60)
kill = KillSwitch(triggers=[
    drawdown_trigger(0.15),          # 15%回撤触发
    sharpe_collapse_trigger(-0.5),   # 滚动Sharpe < -0.5触发
])
```

---

## 五、潜在的坑和注意事项

### 5.1 数据相关

| 坑 | 说明 | 解决方案 |
|----|------|---------|
| **CSV加载只读close列** | `_load_prices` 只取close列，忽略OHLCV | 如需高级特征，自己写Pipeline或用 `features/library.py` 中的函数 |
| **数据量不足** | DSR需要至少30个观测值 | 至少1个月日线或3天1h线 |
| **日期格式不匹配** | 期望解析为datetime index | 确保date列可被 `pd.to_datetime()` 解析 |
| **日期列名不是'date'** | 默认查找'date'列 | 用 `--date-column` 指定或修改代码 |
| **收盘价列名不是'close'** | 默认查找'close'列 | 用 `--close-column` 指定 |

### 5.2 配置相关

| 坑 | 说明 | 解决方案 |
|----|------|---------|
| **annualization设置错误** | 加密市场用252（股票默认）会导致Sharpe虚高 | 日线设365，1h设8760 |
| **cost_bps过低** | 忽略资金费率会导致回测过于乐观 | 永续合约至少15bps |
| **迭代次数不够** | 30次迭代可能找不到任何幸存者 | 至少50次，最好100次以上 |
| **market_type没设crypto** | 默认为generic，Critic不会检查加密特有风险 | 必须用 `--market-type crypto` |

### 5.3 模型/Agent相关

| 坑 | 说明 | 解决方案 |
|----|------|---------|
| **Claude幻觉** | CodeAgent可能生成不存在的API调用 | 沙箱会阻止未知import，但逻辑错误无法捕获 |
| **策略同质化** | Claude可能在多轮迭代中生成类似策略 | Correlation和PCA门会拦，但--target建议≤5 |
| **Prompt不够具体** | 模糊的market_description导致策略偏离实际 | 写得越详细越好 |
| **API费用** | 100次迭代约~$2-3，200次约$5 | 用prompt caching降低成本，model选sonnet |
| **温度设置** | HypothesisAgent 0.6，Critic 0.3，Code 0.2 | 可微调，但默认值经过测试 |

### 5.4 验证相关

| 坑 | 说明 | 解决方案 |
|----|------|---------|
| **DSR过度严格** | 在加密市场的高噪声下，真正的策略也可能被杀 | 可适当放宽到p<0.10或增加n_trials计数精度 |
| **相关性门槛过低** | max_correlation=0.6可能太宽松 | 建议收紧到0.5 |
| **没有考虑市场状态切换** | 牛市有效的策略在熊市可能爆亏 | 手动做分时期验证 |
| **回测默认使用全部数据** | 没有训练/测试拆分 | 依赖DSR做多重检验惩罚，但建议额外做前进验证 |

### 5.5 生产化相关

| 坑 | 说明 | 解决方案 |
|----|------|---------|
| **没有实盘接口** | 项目不包含交易所API集成 | 需要自己写执行层 |
| **没有实时数据流** | 项目接收的是历史DataFrame | 需要自己写数据管道 |
| **订单簿模拟缺失** | 回测假设按收盘价成交 | 通过增加slippage成本近似 |

### 5.6 核心认知警告

> **如果关卡杀了你最喜欢的策略，是策略有问题，不是关卡有问题。**
> 加更多数据。诚实计算你的试验次数。或者承认这个边缘可能根本不存在。

具体到BTC量化：
- 如果CLI跑了200轮一个幸存者都没有，**这很可能是一个真实的信号**：BTC日线可能确实没有可交易的时间序列动量/均值回复因子
- 不要因此降低DSR阈值或修改关卡逻辑
- 可以尝试：更高质量数据（1h线代替日线）、更准确的成本（不同资金费率场景）、更好的市场描述引导Claude

---

## 六、总结

### 项目优势
1. **统计严谨**：DSR + Purged CV 是学术界已验证的多重检验惩罚方法
2. **自动化高**：从想法到代码到验证，全流程自动化
3. **加密原生**：CriticAgent已内置crypto风险模板
4. **可审计**：每个试验记录在SQLite，n_trials诚实计数
5. **低依赖**：仅5个核心依赖，扩展性强

### 项目局限
1. **数据输入单一**：只接受close列CSV
2. **无执行层**：不包含交易所API集成
3. **无截面多资产**：单策略单品种设计（目前是单标的）
4. **验证框架不能覆盖所有加密特有风险**：交易所宕机、资金费率动态、清算螺旋需额外处理

### 最佳实践建议

| 阶段 | 行动 |
|------|------|
| 数据准备 | 使用币安官方数据或ccxt拉取，确保日期格式正确 |
| 参数调优 | cost_bps=10-15, annualization=365/8760, market-type=crypto |
| 描述编写 | market_description要详细，包含微观结构、参与者和行为模式 |
| 预算规划 | 100次迭代约$3，200次约$5 |
| 结果验证 | 对幸存策略做前进验证 + 分时期测试 |
| 生产化 | 自己写执行层，用kill_switch做风控 |
