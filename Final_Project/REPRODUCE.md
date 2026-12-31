# 重現研究

從 repo 根目錄開始，建議使用 Python 3.9 的獨立虛擬環境。附錄保留原始相對路徑，以下指令均在同一目錄執行。只閱讀報告或查看結果時可略過安裝。

~~~bash
cd Final_Project/Appendix
python -m pip install -r requirements.txt
python restore_features.py
python txo_option_only_nen_polars.py --device cpu --export-features-only --output-dir runs/features
~~~

還原腳本使用 Python 標準函式庫，會將 [features](Appendix/features/) 的 gzip 分段還原為四份 CSV，逐份核對 SHA-256。請預留約 1.8 GB 空間。三份 Polars 輸出內容相同，只封存一次。最後一行會從原始 TXO 資料重新產生特徵，可與還原檔比對。

完整模型訓練與 SABR 分析可分開執行。下列指令使用程式預設參數，輸出到新目錄。若要對照特定實驗，請查閱保存的參數與調參紀錄。

~~~bash
python txo_option_only_nen_polars.py --run-seagull --device cpu --output-dir runs/seagull
python txo_sabr_feature_importance_polars.py --output-dir runs/sabr
~~~

### 附錄索引

- [資料切分](Appendix/option%20data/)與[預測變數規劃](Appendix/txo_ml_predictor_plan.md)
- [主要程式](Appendix/txo_option_only_nen_polars.py)、[初版回測](Appendix/txo_seagull_mvp_outputs/)與[調參紀錄](Appendix/txo_hparam_search_all/)
- [策略參數](Appendix/txo_hparam_backtest_outputs/txo_strategy_parameter_versions.csv)、[敏感度分析](Appendix/txo_condition_sensitivity_outputs/)與 [SABR 特徵重要性](Appendix/txo_sabr_analysis_outputs/txo_sabr_feature_importance_report.md)
