# 期末專案｜用機器學習預測臺指選擇權報酬與波動狀態

National Tsing Hua University · Prof. Han · 張哲維 ? 111071049

[HackMD](https://hackmd.io/vnANyzm-RRe_6iO-UX7JRg) ? [Appendix](Final_Project/Appendix/) ? [Reproduction](Final_Project/REPRODUCE.md)

## Motivation & Problem Statement
**Machine Learning-Based TXO Option Strategy Using Option Return Prediction and Volatility Regime Forecasting**
因為有觀察到TXO的left side skew有一個很大的gap是一個很好的交易機會(如果數據沒有問題) 以及價外put的IV異常的高
因此想要進行option trading，並且從論文中獲取option的ML方法，並藉此發掘好的交易機會以及option predictor來提升sharpe ratio

我認為在volatility在所有的交易、獲利方法中都扮演一個非常重要的角色，但是自己對volatility並沒有除了觀察VIX以外實際使用的機會。如今社群網路發達，在網路上看到許多量化交易員發布關於regime相關的文章，因此萌生了想要使用volatility搭配ML來forecast regime的想法
## Methodology
### 交易結構
賣出中度價外 put 
買進中度價外 call 
買進更低履約價、但仍具流動性的避險 put

策略中包含保護 put，但不使用非常 deep OTM 的選擇權。原因是深價外選擇權通常有以下問題：

1. 價格太小，IV 對價格變動非常敏感。
2. 成交量較低，可能有 stale price 問題。
3. bid-ask spread 可能很大。(雖然資料中沒有ba)
4. 反推 IV 時容易產生異常。
5. 策略回測可能被資料雜訊扭曲。

預期情況
到期策略payoff為
$$
Payoff = -max(K_1 - S_T, 0) + max(S_T - K_2, 0) + max(K_0 - S_T, 0) + Net Premium
$$
![image](Final_Project/figures/HyVw1-iWfl.png)

* 市場明顯上漲 $S_T > K_2$ : 買進的 call 開始有價值，賣出的 put 與保護 put 到期歸零 是expected return最大的情況
* 盤整 $K_1 < S_T \leq K_2$ : 三個選擇權大多可能到期歸零。如果一開始是 net credit，策略可以保留初始premium，獲得小幅獲利。
* 市場下跌 沒有跌破$K_0$
 $K_0 < S_T \leq K_1$ : 賣出的 put 開始虧損，而保護 put 尚未完全發揮作用。
這是策略主要的虧損區間
* 暴跌 $S_T \leq K_0$ : 賣出的 put 持續虧損，但保護 put 開始抵銷損失。
因此，策略的最大損失受到限制，不會變成裸賣 put 的無限制左尾風險。

### 預測option return
使用TXO option data計算出數個predictor variable，並使用non-linear model, 並且藉由Optuna等ML方法來預測出最好的option return的交易機會，買進其選擇權，
**關於ML模型的選用**
![image](Final_Project/figures/BkbRBdYgfl.png)
![image](Final_Project/figures/BkxmK9txGe.png)
(from paper1)
在我們選看的第一篇論文中 已經很明確的知道在這方面表現最好的就是non-linear ensemble model，所以我們後續也只會用這一個ML model進行這一方面的訓練，但是會透過Optuna進行參數的調整

目前的non-linear ensemble model是由equal weight的Random Forest, Gradient-Boosted Regression Trees, Gradient-Boosted Regression Trees with Dropout(Dart), and Feed-Forward Neural Network
預計在套用Optuna之後會獲得的結果為會獲得更加的ML模型權重，並在後續跟equal weight比較
後續我也新增了在nonlinear ensembel ML model調整了各nonlinear model內超參數的研究，不僅僅只是在Optuna架構上進行微調使他只調整ensemble model的weight。
每筆交易的策略價值變化為：Trade PnL = 策略出場價值 - 策略進場價值

### 預測volatility
使用regression 2 來進行volatility 的預測，進行volatility 的feature engneering後使用piecewise linear的模型進行ML

目標是預測未來 realized volatility 是否可能高於目前 implied volatility。

這個設計參考 Regression II 的概念：
不是直接預測 future realized volatility，而是預測：

未來 realized variance - 當前 implied variance

定義 volatility gap：
$$
VolGap = Future RV_h^2 - ATM IV^2
$$
Future RV_h：未來 h 天 realized volatility ATM IV：目前 ATM implied volatility

本研究將 TXO option prices 視為 forward-looking volatility information，並用 ML 萃取其中與 market regime 和 trade outcome 有關的非線性訊號。

並且想要將volatility ML 做為調整部位大小的一種手法，像是經過ML validated的volatility scaling on position。

### 研究版本比較
* 版本一：Baseline Seagull 只使用 skew signal 進場，不使用 ML。 
* 版本二：ML Return Filter 使用 skew signal 加上 p_good filter。 
* 版本三：ML Return Filter + Volatility Regime Filter 同時使用 skew signal、p_good filter、p_vol filter。 
* 版本四:僅僅使用Optuna調整nonlinear ensemble model模型間的權重，不僅僅是使用equal weight。
* 版本五：ML + Regime + Volatility Scaling 在版本三基礎上，根據 volatility regime 調整部位大小。
* 版本六:使用Optuna架構進行超參數調整的績效比較

會用equity curve以及其他數據如sharpe ratio來比較不同版本的績效

## Literature review
### Option Return Predictability with Machine Learning and Big Data, Turan G. Bali†, Heiner Beckmeyer, Mathis Moerke, Florian Weigert

這篇論文使用以下的ML model 來進行機器學習
* linear models
    * are penalized regression models (ridge, lasso, and elastic-net)
    * dimensionality reduction regressions (principal component and partial least squares)

* nonlinear models
    * gradient-boosted regression trees
        * with dropout
        * without dropout
    * random forests
    * fully-connected feed-forward neural networks

* equal-weighted ensembles of all linear
* equal-weighted ensembles of all non-linear

但是跟論文撰寫的2021年相比，2026年的AI相比起來已經進步太多，2021這一個時候LLM甚至還沒有全面的影響我們的生活
因此在這一個AI已經快速進步的時代，我在不懈的努力下找到了一種新的ML方式-Optuna
因為資料量巨大且個人硬體配置極為有限，這一個東西因為資料量巨大且個人硬體配置極為有限，這一個東西可以不停的進行機器學習，直到找出最適合的參數以及model
github repo-https://github.com/optuna

另外因為論文中已經講得非常清楚 因為option payoff是非線性的結構，所以非線性的ML model的return 相較起來都比線性的好很多，因此在這一個用Option data計算predictor之後進行ML的部分我全部都只會使用nonlinear model

### Cross-Section of Option Returns and Volatility
IV-RV spread 可以解釋 option returns
可以做為我們的predictor，查看這一種方法在ML中會不會跟我們主要參考的第一篇論文有相輔相成的效果
支持 IV 與 historical / realized volatility 差距可以預測 option returns 的想法，也就是我們使用 IVRV、IV-HV spread、volatility mispricing 當 feature 的理論來源。
### Using Machine Learning to Predict Realized Variance, Carr, Wu and Zhang

這一篇論文設計了兩種regression approach
1. Regression 1 直接預測variance
```
future realized variance = f(option price features) + error
```
2. Regression 2 預測 realized variance 相對 VIX-style prediction 的 deviation

```
future realized variance = VIX*² + f(option price features) + error
```
**該論文的feature engneering**
建立固定維度的 option price features
1. 每天選擇接近目標 forecast horizon 的兩個 maturities；
2. 對 maturity 做線性插值，使期限固定；
3. 每天以 ATM strike 為中心，選固定數量的 OTM puts 和 calls；
4. 使用固定數量的 options 作為 features；
5. 對 option price 做 normalization，例如用 strike squared 調整，降低 SPX level 的非平穩性。


文中也指出 要是想要複製option portfolio payoff，那麼模型最好是piecewise linear，ReLU FNN 是 piecewise linear，因此比較適合 volatility indexing；Random Forest 雖然可用來比較預測力，但不符合 tradability condition

文中結論指出，Ridge 和 machine learning algorithms 都可以給出更好的 prediction performance；同時使用更多 options 可以提升多數模型的 predictability，但會造成 liquidity issue。
    (SPX option data 可能有很多 strikes，但不是每個都應該用。太遠 OTM 的 options 可能有 illiquidity 或 stale price 問題。)

### Volatility-Managed Portfolios, Moreira & Muir

Volatility-managed portfolio 則是根據前一期 realized variance 調整 exposure：
```
managed_return_{t+1} = c / RV_t × f_{t+1}
```
當 volatility 高時，$1/RV_t$ 變小，所以降低 exposure
當 volatility 低時，$1/RV_t$ 變大，所以提高 exposure

研究結論
* 高波動時降低風險曝險，能顯著提高 factor Sharpe ratios
* 策略在 recession / crisis 中會降低曝險，但仍保留高平均報酬

#### 論文中的regime filter
```
High-vol regime:
rv_20d > 80th percentile
or vix_like_30d > 80th percentile
```
在high vol regime中:
    減少交易
    降低部位
    或者避免 short option premium


## Empirical Studies & Implementation (Data & Analytics)

### Data Source and Sample Construction


由於原始資料中 volume 欄位 coverage 幾乎為 0，因此本研究不使用 option volume related features，避免因為資料缺失造成模型誤判。

原始 option-level data 先被轉換成 strategy-level seagull candidate dataset。每一筆 observation 代表在某一交易日、某一到期日下，可以建立的一組 bullish seagull trade。

策略結構為：

$$
Seagull = -P(K_1) + C(K_2) + P(K_0)
$$

其中：

$$
K_0 < K_1 < S_0 < K_2
$$

腿部選擇條件如下：

| Leg            | Position  | Strike |
| -------------- | --------- | ------ |
| Protective Put | Long Put  | $K_0$  |
| Short Put      | Short Put | $K_1$  |
| Long Call      | Long Call | $K_2$  |

The strike ordering must satisfy:

$$
K_0 < K_1 < S_0 < K_2
$$

$S_0$ TXO 的underlying價格.

---

**Leg Selection Conditions**

All three option legs must have the same:

```text
Date
expiration_date
DTE
S0
```

The strategy only considers contracts with:

$$
7 \leq DTE \leq 30
$$

---

## 1. Short Put Leg

The short put strike is denoted as (K_1).

**Selection Rule**

$$
0.94 \leq \frac{K_1}{S_0} \leq 0.98
$$



The strategy sells a **moderately out-of-the-money put**.

This leg collects option premium and provides the main **short-volatility exposure** of the strategy.

---

**Long Call Leg**

The long call strike is denoted as (K_2).

**Selection Rule**
$$
1.02 \leq \frac{K_2}{S_0} \leq 1.06
$$

**Interpretation**

The strategy buys a **moderately out-of-the-money call**.

This leg gives the strategy **bullish upside exposure**.

---

**Protective Put Leg**

The protective put strike is denoted as (K_0).

**Selection Rule**

$$
0.90 \leq \frac{K_0}{S_0} \leq 0.94
$$

**Interpretation**

The strategy buys a **farther out-of-the-money protective put**, but not an excessively deep OTM put.

This leg limits the downside risk generated by the short put position.


最後得到的 seagull candidate trade 數量為：

| Dataset | Observations |
|---|---:|
| Seagull candidates | 4,986 |
| Features with valid return target | 4,272 |
| Features with valid volatility target | 4,247 |

Return target coverage 為：

$$
\frac{4272}{4986} = 85.68\%
$$

Volatility target coverage 約為：

$$
99.41\%
$$

### Target Variable Construction

本研究建立兩個 machine learning classification targets。

#### Return Prediction Target

第一個模型為 option return model，目標是預測 seagull trade 在固定持有 5 trading days 後是否有正報酬。

進場時策略的 net premium 定義為：

$$
NetPremium_t =
P(K_1)_t - C(K_2)_t - P(K_0)_t
$$

出場成本定義為：

$$
ExitCost_{t+5} =
P(K_1)_{t+5} - C(K_2)_{t+5} - P(K_0)_{t+5}
$$

因此交易損益為：

$$
TradePnL =
NetPremium_t - ExitCost_{t+5}
$$

Return on risk 定義為：

$$
ReturnOnRisk =
\frac{TradePnL}{MaxLoss}
$$

Return model 的 classification target 為：

$$
y_{good} =
\mathbb{1}(ReturnOnRisk > 0)
$$

模型輸出為：

$$
p_{good} = P(y_{good}=1)
$$

#### Volatility Regime Target

第二個模型為 volatility regime model，目標是預測未來 realized variance 是否會大於目前 implied variance。

本研究參考 Carr, Wu, and Zhang 的 Regression II 概念，但不直接預測 future realized volatility，而是建立一個 classification target：

$$
VolGap =
FutureRV_{20d}^{2} - ATMIV^{2}
$$

若：

$$
FutureRV_{20d}^{2} > ATMIV^{2}
$$

則定義：

$$
y_{vol} = 1
$$

否則：

$$
y_{vol} = 0
$$

模型輸出為：

$$
p_{vol} = P(FutureRV_{20d}^{2} > ATMIV^{2})
$$

這個 volatility model 的主要用途不是直接選股或選交易，而是作為 volatility regime filter 或 dynamic sizing signal。

### Machine Learning Features

Return model 使用 option-only predictors、strategy-level predictors、implied volatility skew features，以及 market regime features。

主要 features 包含：

* DTE
* tau
* short_put_moneyness
* long_call_moneyness
* protective_put_moneyness
* net_premium
* premium_to_width
* max_loss
* ATM_IV
* short_put_iv
* long_call_iv
* protective_put_iv
* put_skew
* put_call_iv_gap
* smile_curvature
* skew_z
* IV_RV_spread
* realized_vol_5d
* realized_vol_20d
* realized_vol_60d
* ret_1d
* ret_5d
* ret_20d
* drawdown_20d
* drawdown_60d
* MA_gap_20_60
* high_vol_dummy
* bear_regime_dummy
* strategy_delta
* strategy_gamma
* strategy_theta
* strategy_vega

Volatility regime model 使用較偏向 volatility and regime 的 features：

* ATM_IV
* put_skew
* put_call_iv_gap
* smile_curvature
* skew_z
* IV_RV_spread
* realized_vol_5d
* realized_vol_20d
* realized_vol_60d
* ret_1d
* ret_5d
* ret_20d
* drawdown_20d
* drawdown_60d
* MA_gap_20_60
* high_vol_dummy
* bear_regime_dummy

### Walk-Forward Validation Design

為避免 look-ahead bias，本研究不使用 random split，而是採用 walk-forward validation。

每一個 window 使用：

* 8 years training sample
* 2 years validation sample
* 1 year testing sample

第一個 out-of-sample test year 為 2012，最後一個 test year 為 2023，因此總共有 12 個 OOS testing windows。

資料分布如下：

| Model | Rows | Date Range | Positive Rate | OOS Years |
|---|---:|---|---:|---|
| Return model | 4,272 | 2002-01-22 to 2023-12-22 | 66.15% | 2012-2023 |
| Volatility model | 4,247 | 2002-01-22 to 2023-12-01 | 29.27% | 2012-2023 |

這樣的設計確保模型只使用當時可得的 historical data 訓練，並在未來年份進行 out-of-sample evaluation。

### Nonlinear Ensemble Model

本研究模仿 Bali et al. 的 nonlinear ensemble framework，建立 simplified N-En model。

使用的 nonlinear models 包含：

* Random Forest
* Gradient Boosting
* Dart / XGBoost dropout boosting
* Feed-forward neural network

Simple Average N-En 定義為：

$$
p_{\text{simple}} = \frac{p_{\text{RF}} + p_{\text{GBR}} + p_{\text{Dart}} + p_{\text{FFN}}}{4}
$$

另外，本研究也建立 Optuna-weighted ensemble：

$$
p_{\text{optuna}} = w_{\text{RF}}p_{\text{RF}} + w_{\text{GBR}}p_{\text{GBR}} + w_{\text{Dart}}p_{\text{Dart}} + w_{\text{FFN}}p_{\text{FFN}}
$$

其中 Optuna 只在 validation sample 上尋找 ensemble weights，不使用 testing sample labels，因此不會造成 look-ahead bias。

目前 Optuna 的用途是 ensemble weight optimization，後續有進行 full hyperparameter search。

### Out-of-Sample Model Performance

#### Return Model Results

**Model performance概覽**
![image](Final_Project/figures/rkefN1Mbzg.png)

Return model 的 OOS average performance 如下：

| Model | AUC | Accuracy | Logloss |
|---|---:|---:|---:|
| RF | 0.7369 | 0.7204 | 0.5297 |
| GBR | 0.7344 | 0.7320 | 0.5171 |
| Dart | 0.7406 | 0.7341 | 0.5154 |
| FFN | 0.6114 | 0.6981 | 0.6173 |
| Simple N-En | 0.7416 | 0.7344 | 0.5341 |
| Optuna N-En | 0.7411 | 0.7324 | 0.5208 |

Return model 的 AUC 約為 0.74，代表模型對於 seagull trade 是否為 good trade 具有一定預測能力。

值得注意的是，tree-based models 的表現明顯優於 FFN，這可能是因為目前 trade-level sample size 約只有 4,000 多筆，對 neural network 來說資料量偏少。

#### Volatility Model Results

Volatility regime model 的 OOS average performance 如下：

| Model | AUC | Accuracy | Logloss |
|---|---:|---:|---:|
| RF | 0.7612 | 0.7330 | 0.5587 |
| GBR | 0.7543 | 0.7364 | 0.5511 |
| Dart | 0.7623 | 0.7452 | 0.5483 |
| FFN | 0.7352 | 0.7140 | 0.6284 |
| Simple N-En | 0.7676 | 0.7453 | 0.5521 |
| Optuna N-En | 0.7653 | 0.7384 | 0.5588 |

Volatility model 的 AUC 約為 0.76，表示 option-implied volatility features 對未來 volatility regime 具有預測力。

Simple Average N-En 在 volatility model 上略優於 Optuna-weighted N-En，顯示 equal-weight ensemble 在目前 sample 下具有較好的穩定性。

### Trading Rule Design

本研究比較以下 strategy versions。

#### A. Baseline Seagull

Rule-based baseline 只使用 skew signal：

$$
Trade \quad if \quad skew_z \geq 1.25
$$

#### B. ML Return Filter Simple

使用 simple-average return model：

$$
Trade \quad if \quad skew_z \geq 1.00
$$

and

$$
p_{good,simple} \geq 0.55
$$

#### C. ML Return Filter + Volatility Filter Simple

使用 return model 與 volatility regime model：

$$
Trade \quad if \quad skew_z \geq 1.00
$$

$$
p_{good,simple} \geq 0.55
$$

$$
p_{vol,simple} \leq 0.70
$$

#### D. Optuna-Weighted ML Versions

Optuna versions 使用相同的 trading thresholds，但將 simple-average probabilities 改成 Optuna-weighted probabilities。

#### E. Dynamic Volatility Sizing

Dynamic sizing version 使用 $(p_{vol,simple})$ 調整三條腿的大小。

當 volatility risk 越高時：

* short put size decreases
* long call size slightly decreases
* protective put size increases

定義：

$$
VolRiskScore =
clip\left(
\frac{p_{vol,simple}-0.40}{0.40},
0,
1
\right)
$$

腿部大小為：

$$
q_{short put} = 1.00 - 0.40 \times VolRiskScore
$$

$$
q_{long call} = 1.00 - 0.20 \times VolRiskScore
$$

$$
q_{protective put} = 1.00 + 0.50 \times VolRiskScore
$$

### Backtest Results

Backtest 假設初始資金為 1,000,000，每筆交易 risk budget 為當時資金的 3%，交易期間為2012-01-03 到 2023-12-22
另外，我們的交易次數比較少，因為我在整個交易為了robustness設置了以下的幾個條件
1. 要有符合 DTE 7-30 的 expiration
2. 要找到 protective put $K/S0$ in $[0.90, 0.94]$
3. 要 skew_z 達到門檻
4. ML 版本還要通過 p_good / p_vol 條件

原本有想說不要設置那麼多條件進行測試，但後續發現問題最多的是關於DTE條件的限制，光是去除掉這一個條件就會讓rule-based的策略從4986大幅上升到28,193次
* Sharpe 從 4.48 降到 3.37
* MaxDD 從 -1.72% 惡化到 -17.74%
* Win rate 從 78.83% 降到 63.55%
* ending equity從1,310,107上升到19,597,618

但後來想想畢竟主題是想要查看ML對於交易的影響，後續便放棄了這一個想法，並且限制DTE這一個條件也對研究的robustness有較大的幫助，可以幫我filter掉許多深價外、實際上沒有交易量的option

結果如下：

| Strategy | Sharpe | MaxDD | Win Rate | Trades | Ending Equity |
|---|---:|---:|---:|---:|---:|
| Baseline Seagull | 4.4814 | -1.7218% | 78.83% | 411 | 1,310,107 |
| ML Return Filter Simple | 4.4072 | -1.5495% | 83.05% | 472 | 1,326,407 |
| ML Return + Vol Filter Simple | 4.2254 | -1.5495% | 82.83% | 367 | 1,239,186 |
| ML Return Filter Optuna | 4.2933 | -1.5495% | 82.94% | 469 | 1,313,158 |
| ML Return + Vol Filter Optuna | 3.9478 | -1.5495% | 82.23% | 332 | 1,195,718 |
| Dynamic Size by Simple Vol Model | 3.4599 | -1.5539% | 79.23% | 467 | 1,212,401 |


![txo_seagull_equity_curves_simple_vs_optuna](Final_Project/figures/BJpqQcZWMx.png)

### Interpretation of Empirical Results


Equal weight ML on option return比起原本的rule-based benchmark改善了
* Winrate
* MDD
* 更多的交易次數，
* 最高的ending equity


Specifically:

| Metric | Baseline | ML Return Filter Simple |
|---|---:|---:|
| Win Rate | 78.83% | 83.05% |
| Trades | 411 | 472 |
| Ending Equity | 1,310,107 | 1,326,407 |


ML模型很好的幫我們找到了更多的交易機會，找到了簡單的rule-based找不到的那些

然而rule-based的策略卻還是有著稍高一點的sharpe ratio, 大約是0.08的差距

| Metric | Baseline | ML Return Filter Simple |
|---|---:|---:|
| Sharpe | 4.4814 | 4.4072 |


從我們增加的ending equity以及增加的交易次數以及ending equity可以知道它帶來的副作用是平均的volatility的增加(因為MDD相較baseline是下降的)

而我們設計出來的volatility ML filter減少了交易次數，進而發生了ending equity下降的問題，因此我認為目前這一個ML filter最好不要拿來作為"是否交易"，而是做為調整部位大小的一個信號。

在僅使用 Optuna 調整 nonlinear ensemble 權重的版本中，Optuna-weighted ensemble 並未明顯優於 simple equal-weight ensemble。這表示單純調整 ensemble weights 對交易績效的幫助有限。然而，在後續 full hyperparameter tuning 的版本中，Optuna 不只調整 ensemble weights，也調整各 nonlinear base models 的超參數，因此最終版本的 Optuna N-En 才能取得最佳交易績效。

### Optuna on full hyperparameter on non-linear ensemble model
原本OPTUNA是用來調整模型內參數的GITHUB專案，而不是用來調整Ensemble model之中的weight，因此雖然花了很多時間，我還是訓練了一個train了所有hyperparameter的ensemble model出來

![image](Final_Project/figures/SJDj7pb-zg.png)

交易條件跟之前的東西都一樣


Two nonlinear ensemble methods are compared:

$$
p_{\text{simple}} =
\frac{
p_{\text{RF}} +
p_{\text{GBR}} +
p_{\text{Dart}} +
p_{\text{FFN}}
}{4}
$$

and

$$
p_{\text{Optuna}} =
w_{\text{RF}}p_{\text{RF}} +
w_{\text{GBR}}p_{\text{GBR}} +
w_{\text{Dart}}p_{\text{Dart}} +
w_{\text{FFN}}p_{\text{FFN}}
$$
### Backtest Results

| Strategy | Sharpe | Max Drawdown | Win Rate | Trades | Ending Equity |
|---|---:|---:|---:|---:|---:|
| Baseline Seagull | 4.4814 | -1.72% | 78.83% | 411 | 1,310,107 |
| ML Return Filter Simple | 4.4389 | -1.43% | 83.37% | 469 | 1,327,283 |
| ML Return Filter Plus Vol Filter Simple | 4.0515 | -1.43% | 82.19% | 320 | 1,192,276 |
| ML Return Filter Optuna | 4.5629 | -1.43% | 83.44% | 471 | 1,340,819 |
| ML Return Filter Plus Vol Filter Optuna | 3.8667 | -1.43% | 81.42% | 323 | 1,178,163 |
| Dynamic Size By Simple Vol Model | 3.3883 | -1.43% | 76.03% | 463 | 1,203,892 |

經過這一次調整hyperparameter的Optuna框架調整後，我們成功地找出了在所有的方面都是最優解的模型
最高的sharpe ratio, 最小的MDD, 最高的win rate, 最高的ending equity
就是使用Optuna調整過參數以及weight的ML option return model

然而，我們的volatility model用上了Optuna還是沒有比較明顯的改善，加上這一個filter之後都會對ML return model產生負面的影響，交易次數減少的情況下勝率還在持續下探。


### Robustness and Limitations

volatility model 在本研究中有兩種使用方式。第一種是作為 hard regime filter，也就是當 $p_{vol}$ 過高時直接排除交易。實證結果顯示，這種 binary filter 會大幅降低交易數與 ending equity，可能過於保守。第二種是作為 dynamic position-sizing signal：當模型預測未來波動風險較高時，策略會降低 short put exposure，並提高 protective put exposure。雖然本研究已實作此 dynamic sizing 版本，但目前結果仍未優於 simple return-filter strategy。

### Empirical Conclusion and Thoughts on the Project

The empirical results support the use of nonlinear ML models for TXO option strategy construction.

The return model achieves meaningful OOS predictive power, with AUC around 0.74. The volatility model also performs well, with AUC around 0.76.

Among the trading strategies, the simple-average ML return filter produces the highest ending equity and improves win rate relative to the stricter rule-based baseline.

However, the rule-based baseline still has slightly higher Sharpe ratio, and Optuna-weighted ensemble does not dominate the simple-average ensemble.

It surely was a devestating moment finding out there's not much improvement with all these extra time spent and methods used. The Optuna weighted, voltaility filter, and the dynamic sizing ml method. all of them did not outperform the equal weighted option return machine learning model in the beginning.

The empirical results show that model complexity does not automatically improve trading performance. Simple equal-weight ensembles remain highly competitive, while more complex Optuna-based methods become useful only when hyperparameter tuning is applied to the full modeling pipeline rather than only to ensemble weights.

For me, I think this final result echo back to the famous Occam's razor. Not only in trading, research, and also in our daily life.
We do not have to solve a complicate problem to deliver a great outcome. It is also important to improve those problems which seems easy but solve it in a quicker and more innovative way.
There's one piece of word that I still think about daily from my former colleague during my last internship, it is about how you should treat a trading strategy.
> You should not be developing a new strategy too often since alpha nowadays decay very quickly. But you can always improve your old strategy since you don't have to build from ground up. On the other hand, you have to allocate the same amount of capital no matter you're making 10 or 15 basis points per trade, so you might as well make it more proitable.

There's a lot of times in our life that we make everything so messed up and complicated, but once we slowed down and take a rest is the moment that we see how far we've go. 

**The shortest cut was the detour; the detour was our shortest cut.**

