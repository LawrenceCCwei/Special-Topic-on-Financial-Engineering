# 期末專案｜用機器學習預測臺指選擇權報酬與波動狀態

National Tsing Hua University · 張哲維

[期末簡報（PPTX，10 分鐘版）](Final_Project/TXO_Presentation.pptx) · [完整報告（HackMD）](https://hackmd.io/vnANyzm-RRe_6iO-UX7JRg) · [程式與資料](Final_Project/Appendix/) · [重現步驟](Final_Project/REPRODUCE.md)

臺指選擇權（TXO）的價外賣權隱含波動率偏高時，能否用機器學習挑出更好的進場時機？本研究發現，**單用報酬模型篩選交易的回測表現最佳**。再用波動率模型排除高風險時段，交易次數減少，風險調整後的報酬也跟著下降。

## 研究方法

研究採用看多海鷗策略，賣出價外賣權、買進更低履約價的賣權以限制下檔損失，並買進價外買權參與上漲行情。模型依時間順序逐期訓練與測試，分別預測策略報酬和波動風險，再用 Optuna 調整模型參數與權重。研究也測試了依波動風險調整部位的做法。

## 回測結果

| 策略 | Sharpe 比率 | 最大回撤 | 勝率 | 交易筆數 |
| --- | ---: | ---: | ---: | ---: |
| 基準策略 | 4.48 | −1.72% | 78.83% | 411 |
| 報酬篩選（Optuna） | **4.56** | −1.43% | **83.44%** | 471 |
| 報酬與波動率雙重篩選（Optuna） | 3.87 | −1.43% | 81.42% | 323 |
| 依波動風險調整部位 | 3.39 | −1.43% | 76.03% | 463 |

加入波動率篩選後，交易少了 148 筆，最大回撤仍為 1.43%。這表示在本次回測中，減少交易並未進一步降低最大回撤。基準策略與模型策略採用不同的波動率偏斜門檻，因此兩者的績效差異無法全歸因於機器學習。

[查看六種策略的完整數據](Final_Project/Appendix/txo_hparam_backtest_outputs/txo_seagull_backtest_summary.txt) · [比較資產曲線](Final_Project/Appendix/txo_hparam_backtest_outputs/txo_seagull_equity_curves_simple_vs_optuna.png)
