# Kaggle Store Sales — Time Series Forecasting（模式识别与经贸大数据实践项目）

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-brightgreen)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.4-orange)](https://xgboost.readthedocs.io/)

> **作者**：田玉庆（学号：`2024211972`，班级：`2024219101`，Kaggle 队伍名：`王河东六`）  
> **赛题**：[Kaggle Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **线上实测成绩**：**Public Leaderboard RMSLE = `0.39442`（单次提交排名第 `741` 名）**｜本地 3 折 OOF RMSLE = `0.39028`（泛化偏差仅 `+0.00414`）  
> **任务定位**：机器学习 / 深度学习模式识别方法与零售贸易及宏观经济分析结合

![Kaggle 实时竞赛排名截图（Rank #741, Score 0.39442）](outputs/figures/fig9_kaggle_leaderboard.jpg)

---

## 一、项目亮点与经贸研究发现

本项目针对厄瓜多尔大型连锁零售商 Corporación Favorita 横跨 **54 家门店 × 33 大类商品 = 1,782 条时间序列（3,000,888 条日度观测，2013-01-01 ~ 2017-08-15）**，构建了一套 **严格无未来目标泄漏、多范式模型融合** 的 16 日零售销量预测系统，并定量揭示以下经贸机理：

1. **促销弹性效应显著**：存在促销计划（`onpromotion > 0`）的 SKU 日均销量高达 `1,137.69` 件，对比无促销日的 `158.25` 件提升 **`7.19 倍`**，且在类型 A 大型旗舰商超中杠杆放大最为突出。
2. **突发宏观事件与公共发薪周期**：2016 年 4 月 16 日厄瓜多尔 7.8 级地震后 30 日内全网日均需求激增 **`+17.86%`**；公共部门每月 15 号与月末发薪日拉动日均消费 **`+1.41%`**，周末（周六/日）与节假日补休（Additional/Transfer）呈现强烈尖峰。
3. **美元化石油出口国宏观关联与新店冷启动识别**：量化了国际原油价（`dcoilwtico` 2015 前均价 `$95.63` vs 2016 后均价 `$45.59`）背景下的连锁扩张剪刀差，并通过全周期热力图精准识别出门店 20、21、22、29、36、42、52、53 等滞后开业零销量区间，避免均值污染。

---

## 二、3 折滚动时间窗口验证结果（精确对齐未来 16 天测试跨度）

严格划分 3 组互不重叠的 16 天滚动保留验证集（Fold1：`2017-06-29~07-14`、Fold2：`2017-07-15~07-30`、Fold3：`2017-07-31~08-15`），并在 `log1p(sales)` 空间以 Kaggle 官方评价指标 **RMSLE** 评测：

| 模型架构 | 所属范式 | Fold 1 | Fold 2 | Fold 3 | 3 折平均 RMSLE ↓ | 集成权重 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ridge_Trend` | 多序列向量化线性回归（趋势+星期+油价） | 0.4231 | 0.4179 | 0.5314 | 0.4575 | 0.0% |
| `Hybrid_Ridge_LGBM` | 线性去趋势 + 残差梯度提升混合架构 | 0.3992 | 0.4022 | 0.4334 | 0.4116 | **20.5%** |
| `PyTorch_ResNet` | 实体嵌入（Entity Embedding）残差神经网络 | 0.3878 | 0.4034 | 0.4236 | 0.4050 | **15.2%** |
| `HistGB` | scikit-learn 原生直方图 GBDT | 0.3763 | 0.3975 | 0.4167 | 0.3968 | 0.0% |
| `LightGBM` | 叶子导向高速梯度提升树 | 0.3763 | 0.3981 | 0.4143 | 0.3962 | 0.0% |
| `XGBoost` | GPU CUDA 直方图近似决策树 | **0.3748** | 0.4001 | **0.4032** | **0.3927** | **64.3%** |
| **`Ensemble_Weighted`** | **NNLS 多范式加权集成 + 零活跃系列守卫** | **0.3725** | **0.3931** | **0.4053** | **0.3903** | **100%** |

![7 种模型滚动验证对比与集成权重](outputs/figures/fig5_model_cv_comparison.png)
![宏观油价、销量趋势与地震冲击](outputs/figures/fig1_macro_sales_oil_earthquake.png)
![特征增益与经贸归因](outputs/figures/fig6_feature_importance_econ.png)

---

## 三、目录结构

```text
Kaggle经贸项目_StoreSales/
├── data/                        # 官方 7 份 CSV 原始数据集（大文件已在 .gitignore 忽略）
├── src/
│   ├── eda_analysis.py          # 经贸统计指标计算与图 1~4 绘制
│   ├── features.py              # 83 维防泄漏时序、油价、节假日与促销特征构造
│   ├── train_models.py          # 6 类模型 3 折滚动验证、NNLS 融合与全量测试推理
│   ├── visualize_results.py     # 模型对比、特征增益归因、误差诊断与预测走势出图
│   └── generate_report.py       # 自动化生成学术级 Word 与 PDF 项目报告
├── notebooks/
│   └── store_sales_pipeline.ipynb  # 一站式纯代码复现 Notebook（12 格）
├── outputs/
│   ├── figures/                 # 8 张高清 PNG 分析与评估图表
│   └── metrics/                 # CV 结果明细、特征重要性、分品类误差与 JSON 汇总
├── submission/
│   └── submission.csv           # 可直接提交 Kaggle 的 28,512 行预测结果
├── report/
│   ├── Kaggle_StoreSales_项目报告_田玉庆_2024211972.docx
│   └── Kaggle_StoreSales_项目报告_田玉庆_2024211972.pdf
├── 代码讲解手册_Kaggle_StoreSales.html
├── requirements.txt
└── README.md
```

---

## 四、一键复现运行指南

```bash
pip install -r requirements.txt
python src/eda_analysis.py
python src/train_models.py
python src/visualize_results.py
python src/generate_report.py
```

---

## 五、上传至 GitHub 展示方法（零基础网页版，无需安装 Git）

1. 登录 [GitHub](https://github.com/) → 点击右上角 **`+`** → **`New repository`**，填写仓库名（如 `kaggle-store-sales-econ-ml`），选择 **`Public`**，点击 **`Create repository`**。
2. 在新建的空仓库页面点击 **`uploading an existing file`**。
3. 打开本地项目目录 `Kaggle经贸项目_StoreSales/`，**全选除 `data/` 外的其余目录和文件**（`src/`、`notebooks/`、`outputs/figures/`、`outputs/metrics/`、`report/`、`submission/`、`README.md`、`requirements.txt`、`.gitignore`、`代码讲解手册_Kaggle_StoreSales.html`，共约 27 个文件、总计仅约 7 MB）直接拖入网页上传框（**切勿拖入 121 MB 的 `data/train.csv`**）。
4. 在底部填写提交信息 `Initial commit: Kaggle Store Sales (LB 0.39442, Rank 741)` → 点击 **`Commit changes`**。
5. 上传完成后，GitHub 首页会自动渲染本 `README.md`、Kaggle 排名截图与分析图表，直接复制仓库链接 `https://github.com/<你的用户名>/kaggle-store-sales-econ-ml` 即可提交给老师！
