# Special Topic on Financial Engineering

National Tsing Hua University · Prof. Han · 張哲維

## 期末專案｜用機器學習預測臺指選擇權報酬與波動狀態

[完整研究報告](Final_Project/README.md) · [HackMD 原文](https://hackmd.io/vnANyzm-RRe_6iO-UX7JRg) · [程式與資料附錄](Final_Project/Appendix/) · [HW6 筆記本](HW6/high_skew_short_put_2.ipynb)

這個專案探討一個交易問題。當臺指選擇權的價外賣權隱含波動率偏高時，用模型篩選進場時機，能否改善看多海鷗策略的績效？研究以賣出價外賣權、買進更低履約價賣權和買進價外買權組合部位，採用逐期向前驗證，比較報酬預測與波動率篩選的效果。

### 回測摘要

在[調參後的回測](Final_Project/Appendix/txo_hparam_backtest_outputs/txo_seagull_backtest_summary.txt)中，Optuna 加權的報酬模型取得最高的 Sharpe。再加入波動率篩選後，交易次數與 Sharpe 都下降。基準與模型使用不同的偏斜門檻，因此不能將差異全歸因於模型。

| 策略 | Sharpe | 最大回撤 | 交易筆數 |
| --- | ---: | ---: | ---: |
| 基準策略 | 4.48 | −1.72% | 411 |
| 報酬篩選（Optuna） | 4.56 | −1.43% | 471 |
| 報酬與波動率雙重篩選（Optuna） | 3.87 | −1.43% | 323 |

![不同進場與部位管理規則的回測資產曲線](Final_Project/Appendix/txo_hparam_backtest_outputs/txo_seagull_equity_curves_simple_vs_optuna.png)

### 重現研究

從 repo 根目錄開始，建議使用 Python 3.9 的獨立虛擬環境。附錄保留原始相對路徑，以下指令均在同一目錄執行。只閱讀報告或查看結果時可略過安裝。

~~~bash
cd Final_Project/Appendix
python -m pip install -r requirements.txt
python restore_features.py
python txo_option_only_nen_polars.py --device cpu --export-features-only --output-dir runs/features
~~~

還原腳本使用 Python 標準函式庫，會將 [features](Final_Project/Appendix/features/) 的 gzip 分段還原為四份 CSV，逐份核對 SHA-256。請預留約 1.8 GB 空間。三份 Polars 輸出內容相同，只封存一次。最後一行會從原始 TXO 資料重新產生特徵，可與還原檔比對。

完整模型訓練與 SABR 分析可分開執行。下列指令使用程式預設參數，輸出到新目錄。若要對照特定實驗，請查閱保存的參數與調參紀錄。

~~~bash
python txo_option_only_nen_polars.py --run-seagull --device cpu --output-dir runs/seagull
python txo_sabr_feature_importance_polars.py --output-dir runs/sabr
~~~

### 附錄索引

- [資料切分](Final_Project/Appendix/option%20data/)與[預測變數規劃](Final_Project/Appendix/txo_ml_predictor_plan.md)
- [主要程式](Final_Project/Appendix/txo_option_only_nen_polars.py)、[初版回測](Final_Project/Appendix/txo_seagull_mvp_outputs/)與[調參紀錄](Final_Project/Appendix/txo_hparam_search_all/)
- [策略參數](Final_Project/Appendix/txo_hparam_backtest_outputs/txo_strategy_parameter_versions.csv)、[敏感度分析](Final_Project/Appendix/txo_condition_sensitivity_outputs/)與 [SABR 特徵重要性](Final_Project/Appendix/txo_sabr_analysis_outputs/txo_sabr_feature_importance_report.md)

HW6 和 SPX、VIX 探索筆記本獨立於 TXO 主流程。依筆記本另需 Jupyter、Plotly、requests 或 yfinance，部分儲存格使用 Google Colab 和個人雲端硬碟路徑，執行前請調整資料來源。
