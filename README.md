# 游戏评论时序预测与衰退预警

## 项目概述
基于 Steam 游戏评论数据，构建多步时序预测与衰退风险预警模型。
- 主任务：热度（评论量对数）与口碑（好评率）多步回归预测。
- 辅任务：衰退风险二分类（未来热度显著下降）。
- 特征：热度历史 + 情绪（VADER 聚合）+ 元数据（价格、免费/EA、语言数、类型等）；已取消主题特征。
- 模型：LSTM 与 Transformer，对比消融（h_only / h_sent / full_no_topic）。

## 目录结构（关键脚本）
- `steam-data-preprocessing.py`：元数据清洗、评论周聚合、基础周表与对齐日志。
- `filter_and_sequence.py`：按评论数/跨度/有效周数筛选样本，生成 `dataset_weekly.csv`。
- `merge_features.py`：合并周统计 + 情绪 + 元数据，输出 `dataset_weekly_with_features.csv`。
- `ts_dataset.py`：窗口构建、标准化、特征组（无主题）。
- `train_lstm.py` / `train_transformer.py`：多任务回归训练，支持消融组。
- `run_ablation.py`：批量回归消融（h_only / h_sent / full_no_topic）。
- `train_decline.py` / `run_decline_ablation.py`：衰退分类训练与消融。
- `eval_stepwise.py`：输出 t+1…t+4 的 MAE/RMSE/损失（回归）。
- `visualize_analysis.py`：热度/口碑趋势、情绪趋势可视化（示例游戏）。
- `visualize_attention.py`：Transformer 注意力热力图（示例游戏）。
- `show_top_game_meta.py`：打印评论周数最多游戏的元数据。

## 运行依赖
```bash
pip install -r requirements.txt
```
需要本地已存在的原始数据：
- `games.json`
- `Game Reviews/` 目录下的评论 CSV

## 复现流程
1. 数据预处理与筛选（生成周级表与筛选后的游戏）  
   ```bash
   python steam-data-preprocessing.py
   python filter_and_sequence.py
   ```
2. 合并特征（仅情绪+元数据）  
   ```bash
   python merge_features.py
   ```
3. 回归训练与消融（热度/口碑多步预测）  
   ```bash
   python run_ablation.py
   ```
   最优模型权重：`lstm_best.pt`、`transformer_best.pt`；结果表：`processed/ablation_results.csv`
4. 衰退分类训练与消融  
   ```bash
   python run_decline_ablation.py
   ```
   结果表：`processed/decline_ablation_results.csv`
5. 分步误差评估（t+1…t+4）  
   ```bash
   python eval_stepwise.py
   ```
   输出：`processed/step_eval_lstm.csv`、`processed/step_eval_transformer.csv`
6. 可视化（示例游戏为评论周数最多的 app_id）  
   ```bash
   python visualize_analysis.py        # 热度/口碑/情绪趋势
   python visualize_attention.py       # 注意力热力图
   python show_top_game_meta.py        # 打印示例游戏元数据
   ```

## 主要结果
- 回归消融：情绪特征显著改善口碑预测，元数据提升口碑但会拉高热度误差；Transformer 相比 LSTM 仅小幅提升。  
- 衰退分类（F1/AUC）：历史热度主导，情绪有微弱增益，元数据贡献有限；AUC 在 ~0.81–0.83 区间。
- 分步误差：热度 MAE（t+1≈0.29，t+4≈0.33）；口碑 MAE（t+1≈0.20，t+4≈0.22），整体训练有效。

## 说明  
- 情绪特征依赖 VADER；当前仓库假定 `processed/sent_weekly_features.csv` 已生成。  
- 所有脚本默认特征组为 `full_no_topic`，消融组见 `run_ablation.py` / `run_decline_ablation.py`。
- 因数据文件过大无法全部上传，请在https://huggingface.co/datasets/wqzerrrr/GamePopularityPredictiondataset查看剩余原始数据或结果数据

