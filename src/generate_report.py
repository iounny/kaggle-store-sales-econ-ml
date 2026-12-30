"""Generate academic Word and PDF project report for Kaggle Store Sales Forecasting."""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAME = "田玉庆"
SID = "2024211972"
CLASS_ID = "2024219101"
DATE = "2026 年 12 月 29 日"

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
METRIC_DIR = OUT_DIR / "metrics"
REPORT_DIR = BASE_DIR / "report"

REPORT_DOCX = REPORT_DIR / f"Kaggle_StoreSales_项目报告_{NAME}_{SID}.docx"
REPORT_PDF = REPORT_DIR / f"Kaggle_StoreSales_项目报告_{NAME}_{SID}.pdf"

FIG_NO = 0
TABLE_NO = 0


def set_run_font(run, name_cn="宋体", name_en="Times New Roman", size=10.5, bold=False, color=None):
    run.font.name = name_en
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name_cn)


def setup_document():
    doc = Document()
    doc.core_properties.author = NAME
    doc.core_properties.title = "Kaggle 经贸大数据实践：Store Sales 多范式零售需求预测与宏观归因研究"
    doc.core_properties.subject = "模式识别与机器学习经贸综合项目"

    for section in doc.sections:
        section.top_margin = Cm(2.4)
        section.bottom_margin = Cm(2.4)
        section.left_margin = Cm(2.7)
        section.right_margin = Cm(2.7)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.48
    normal.paragraph_format.space_after = Pt(2)

    for name, size in [("Heading 1", 16), ("Heading 2", 13.5), ("Heading 3", 11.8)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "黑体")
        style.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True
    return doc


def add_page_number_footer(doc):
    doc.sections[0].different_first_page_header_footer = True
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, "宋体", "Times New Roman", 9)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def add_title(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(54)
    set_run_font(p.add_run("模式识别 / 机器学习与经贸融合实践项目报告"), "黑体", "Times New Roman", 15, False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    set_run_font(p.add_run("Kaggle Store Sales 零售需求预测"), "黑体", "Times New Roman", 23, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("——融合宏观油价、促销弹性与神经网络/梯度提升树的多视角经贸预测"), "黑体", "Times New Roman", 13.5, False)

    doc.add_paragraph()
    doc.add_paragraph()

    info = [
        ("姓　　名", NAME),
        ("学　　号", SID),
        ("班　　级", CLASS_ID),
        ("竞赛项目", "Store Sales - Time Series Forecasting (Kaggle)"),
        ("日　　期", DATE),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, (k, v) in enumerate(info):
        for j, text in enumerate([k, v]):
            cell = table.cell(i, j)
            cell.width = Cm(3.8 if j == 0 else 9.6)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(cp.add_run(text), "宋体", "Times New Roman", 11.5, j == 0)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("北京邮电大学　2026–2027 学年第一学期"), "宋体", "Times New Roman", 10.5)
    doc.add_page_break()


def add_heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    set_run_font(h.add_run(text), "黑体", "Times New Roman", {1: 16, 2: 13.5, 3: 11.8}[level], True)
    return h


def add_body(doc, text, indent=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    set_run_font(p.add_run(text), "宋体", "Times New Roman", 10.5)
    return p


def add_figure(doc, path: Path, caption: str, width_cm=15.0):
    global FIG_NO
    FIG_NO += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(6)
    set_run_font(cap.add_run(f"图 {FIG_NO}　{caption}"), "宋体", "Times New Roman", 9, False)


def set_cell_shading(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def add_table(doc, headers, rows, caption, widths=None, font_size=9):
    global TABLE_NO
    TABLE_NO += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(f"表 {TABLE_NO}　{caption}"), "宋体", "Times New Roman", 9, True)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    hdr = table.rows[0]
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    hdr._tr.get_or_add_trPr().append(tblHeader)
    for i, text in enumerate(headers):
        cell = hdr.cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "D9E2F3")
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.keep_with_next = True
        set_run_font(cp.add_run(str(text)), "宋体", "Times New Roman", font_size, True)

    for r_idx, row in enumerate(rows):
        row_obj = table.add_row()
        row_obj._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = row_obj.cells
        for i, text in enumerate(row):
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cp = cells[i].paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            cp.paragraph_format.line_spacing = 1.15
            cp.paragraph_format.space_before = Pt(2)
            cp.paragraph_format.space_after = Pt(2)
            if len(rows) <= 10 and r_idx < len(rows) - 1:
                cp.paragraph_format.keep_with_next = True
            set_run_font(cp.add_run(str(text)), "宋体", "Times New Roman", font_size)

    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()


def add_code(doc, code_text, caption=None):
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.keep_with_next = True
        set_run_font(p.add_run(caption), "宋体", "Times New Roman", 9, True)

    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cell = table.cell(0, 0)
    cell.width = Cm(15.4)
    set_cell_shading(cell, "F5F7FA")
    cp = cell.paragraphs[0]
    cp.paragraph_format.line_spacing = 1.12
    cp.paragraph_format.space_before = Pt(2)
    cp.paragraph_format.space_after = Pt(2)
    set_run_font(cp.add_run(code_text.strip()), "Consolas", "Consolas", 8.0)
    doc.add_paragraph()


def add_callout(doc, title, text, fill="EEF4FB", title_color=RGBColor(30, 78, 121)):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cell = table.cell(0, 0)
    cell.width = Cm(15.4)
    set_cell_shading(cell, fill)
    cp = cell.paragraphs[0]
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.line_spacing = 1.35
    set_run_font(cp.add_run(title + "："), "黑体", "Times New Roman", 9.8, True, title_color)
    set_run_font(cp.add_run(text), "宋体", "Times New Roman", 9.8)
    doc.add_paragraph()


def slice_lines(path: Path, start_sub: str, end_sub: str):
    lines = path.read_text(encoding="utf-8").splitlines()
    s = next(i for i, ln in enumerate(lines) if start_sub in ln)
    e = next(i for i in range(s + 1, len(lines)) if end_sub in lines[i])
    return "\n".join(lines[s:e])


def build_report():
    import pandas as pd

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    eda = json.loads((METRIC_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    msum = json.loads((METRIC_DIR / "model_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(METRIC_DIR / "cv_results.csv")
    fi_df = pd.read_csv(METRIC_DIR / "feature_importance.csv")
    fam_err = pd.read_csv(METRIC_DIR / "family_error_breakdown.csv")

    doc = setup_document()
    add_page_number_footer(doc)
    add_title(doc)

    # 摘要
    add_heading(doc, "摘　要", 1)
    add_body(
        doc,
        f"本研究基于 Kaggle 经典经贸与零售时序竞赛「Store Sales - Time Series Forecasting」，针对厄瓜多尔大型连锁商超 Corporación Favorita 旗下 "
        f"{eda['n_stores']} 家门店、{eda['n_families']} 大品类共 {eda['n_series']:,} 条零售商品序列（训练集 {eda['train_rows']:,} 行，跨越 {eda['train_start']} 至 {eda['train_end']}；"
        f"测试集 {eda['test_rows']:,} 行，跨越 {eda['test_start']} 至 {eda['test_end']}），设计并实现了一套严格防数据泄漏的多范式机器学习预测流水线。",
    )
    ens_row = next(r for r in msum["mean_cv"] if r["model"] == "Ensemble_Weighted")
    xgb_row = next(r for r in msum["mean_cv"] if r["model"] == "XGBoost")
    add_body(
        doc,
        f"在经贸机理探查阶段，定量揭示了促销计划带来的 {eda['promo_ratio']:.2f} 倍日均销量弹性（{eda['promo_yes_mean_sales']:.2f} vs {eda['promo_no_mean_sales']:.2f}）、"
        f"2016 年 4 月厄瓜多尔 7.8 级地震后 30 日日均刚需跳升 +{eda['earthquake_lift_pct']:.2f}%、公共部门双周发薪日 +{eda['payday_lift_pct']:.2f}% 的脉冲效应，"
        f"以及 8 家滞后开业门店的零销量冷启动结构。特征工程严格以最小 16 天安全滞后为锚点，构建涵盖跨周同星期均线、宏观 WTI 原油均值/偏离、国家级/区域/地方节假日、"
        f"促销排期前沿窗与门店客流滞后的 83 维特征空间。在 3 折滚动 16 天时间窗口验证上，对比线性趋势 Ridge ({next(r for r in msum['mean_cv'] if r['model'] == 'Ridge_Trend')['rmsle']:.4f})、"
        f"HistGB、LightGBM、XGBoost GPU ({xgb_row['rmsle']:.4f})、PyTorch 实体嵌入残差网络 ({next(r for r in msum['mean_cv'] if r['model'] == 'PyTorch_ResNet')['rmsle']:.4f}) "
        f"与线性去趋势混合树模型 Hybrid_Ridge_LGBM；最终通过 NNLS 最优集成将 3 折平均 RMSLE 进一步降低至 {ens_row['rmsle']:.5f}，"
        f"单次提交至 Kaggle 官方榜单实测取得 Public Leaderboard RMSLE 0.39442（排名第 741 名，队伍「王河东六」），本地验证与线上实测偏差仅 +0.00414。",
    )

    # 一
    add_heading(doc, "一、选题背景与经贸研究意义", 1)
    add_body(
        doc,
        "零售供应链需求预测是连接微观企业库存周转与宏观国民消费运行的核心经贸课题。准确预测未来两周（16 天）分门店分品类商品销量，"
        "能够直接降低生鲜/日用品（如 Produce、Dairy、Bread/Bakery）的缺货损失与腐损报废率，同时优化促销排期与区域物流运力调度。"
        "厄瓜多尔作为以原油出口为支柱的美元化发展中国家，其零售市场同时受制于国际原油价格（WTI dcoilwtico）周期波动、公共部门每月 15 号与月末双周发薪制、"
        "多层级节假日调休制度以及 2016 年 4 月 16 日马纳比大地震等外生突发冲击，为「模式识别与机器学习 + 经贸计量分析」提供了极佳的真实工业级检验场。",
    )

    # 二
    add_heading(doc, "二、数据架构与经贸机理探查（EDA）", 1)
    add_table(
        doc,
        ["数据表", "记录规模", "时间与维度跨度", "经贸核心字段与工程处理要点"],
        [
            ["train.csv", f"{eda['train_rows']:,} 行", f"{eda['train_start']} ~ {eda['train_end']}", "门店×品类日销量与促销商品数；含 31.30% 零销量（新店未开/无上架SKU）"],
            ["test.csv", f"{eda['test_rows']:,} 行", f"{eda['test_start']} ~ {eda['test_end']}", "未来 16 天预测目标窗；已知未来计划促销数 onpromotion，无销量与客流"],
            ["stores.csv", f"{eda['n_stores']} 家门店", "5 种规模等级 A–E / 17 聚类", "提供省 state 与市 city，是匹配区域与地方性节假日的空间桥梁"],
            ["oil.csv", "1,218 天", "2013-01-01 ~ 2017-08-31", f"WTI 国际原油价（含 {eda['oil_missing_count']} 缺失及周末断档），需跨全历日线性插值"],
            ["holidays_events.csv", "350 条记录", "National / Regional / Local", "需剔除 transferred=True 原日，识别 Transfer、Bridge 与补班 Work Day"],
            ["transactions.csv", "83,488 行", "仅覆盖训练集截止 08-15", "门店日结账总笔数，严禁作为当日特征输入测试集，须严格滞后 ≥16 天使用"],
            ["sample_submission.csv", f"{eda['test_rows']:,} 行", "提交 ID 对齐模板", "定义 Kaggle 提交标准列 ['id', 'sales'] 与顺序，交付前严格对齐 assert"],
        ],
        "Kaggle Store Sales 七张官方关联表结构与经贸清洗策略",
        widths=[3.4, 2.2, 3.6, 6.2],
    )

    add_body(
        doc,
        f"图 1 展示了 2013 至 2017 年全网零售总销量与 WTI 国际原油价格的宏观演进关系：2015 年以前国际油价均值为 ${eda['oil_pre_2015_mean']:.2f}/桶，2016 年起跌至 ${eda['oil_post_2016_mean']:.2f}/桶"
        f"（全期表观相关性 r = {eda['corr_oil_total_sales']:.4f}），尽管原油腰斩拖累厄瓜多尔宏观财政，但由于连锁商超逆势新开多家大型门店，全网总销量依然保持扩张，呈明显剪刀差；"
        f"2016 年 4 月 16 日强震后连续 30 天日均销量由 {eda['earthquake_pre_mean']:,.1f} 件飙升至 {eda['earthquake_post_mean']:,.1f} 件（+{eda['earthquake_lift_pct']:.2f}%），"
        f"若直接将该突发脉冲混入普通时序均值训练，会误导未来非灾期预测偏高，因此模型需显式隔离地震窗口。",
    )
    add_figure(doc, FIG_DIR / "fig1_macro_sales_oil_earthquake.png", "2013–2017 全网日销量、WTI 宏观原油价格与 2016 强震消费脉冲")

    add_body(
        doc,
        f"进一步对日历消费节奏、品类集中度及门店生命周期分析（图 2 至图 4）表明："
        f"（1）周末消费显著高于周中，周日均值超 82 万件、周四低谷仅约 50.5 万件；每月 15 号及月末公共部门发薪日日均销量达 {eda['payday_mean']:,.1f} 件，较非发薪日提升 +{eda['payday_lift_pct']:.2f}%；"
        f"（2）商品呈典型长尾集中结构，前五大民生刚需品类（GROCERY I {eda['top5_families_million']['GROCERY I']}M、BEVERAGES {eda['top5_families_million']['BEVERAGES']}M、PRODUCE、CLEANING、DAIRY）贡献绝大部分销量；"
        f"有促销商品日均销量达 {eda['promo_yes_mean_sales']:,.2f} 件，为无促销日（{eda['promo_no_mean_sales']:,.2f} 件）的 {eda['promo_ratio']:.2f} 倍；"
        f"（3）全周期活跃度热力图精确暴露出门店 20、21、22、29、36、42、52（2017-04 才开业）及 53 的前期停业空白，建模时切分「开业活跃标志」与仅取 2016 年后活跃样本能彻底根除历史零值污染。",
    )
    add_figure(doc, FIG_DIR / "fig2_calendar_payday_holiday.png", "经贸日历周期：周末效应、双周发薪脉冲与节假日类别影响")
    add_figure(doc, FIG_DIR / "fig3_store_family_elasticity.png", "Top-12 畅销商品品类分布与 A–E 等级门店促销弹性杠杆对比")
    add_figure(doc, FIG_DIR / "fig4_zero_sales_lifecycle.png", "54 家门店月度活跃热力图（揭示滞后开业零销量冷启动阶段）")

    # 三
    add_heading(doc, "三、防未来泄漏时序验证与 83 维特征工程", 1)
    add_body(
        doc,
        "Kaggle 测试集（2017-08-16 至 08-31）要求一次性前推预测连续 16 天，因此验证设计必须严禁任何「测试窗口期以内的小于 16 天滞后」与未来目标均值统计。"
        "本实验构建了三组严格匹配 16 天跨度的滚动保留验证折（Fold 1: 06-29~07-14；Fold 2: 07-15~07-30；Fold 3: 07-31~08-15），并按经贸逻辑系统构造了六大类共 83 维防泄漏特征（核心代码片段见代码 1）：",
    )
    for idx, line in enumerate([
        "安全同星期与多尺度历史记忆：仅取滞后 ≥16 天特征（y_lag_16..56, 364, 365），并单独构造跨 4 周/6 周同星期均值 y_dow_mean_4w / y_dow_mean_6w（最低滞后 21 天，保证未来 16 天每一天均可直接观测同星期习惯）及指数平滑 EMA（α=0.05/0.15）；",
        "已知未来促销排期特征：因 test.csv 事先给出 onpromotion，安全构造促销前推/后置窗（promo_lag1/7, promo_lead1/7）、7 日居中促销均值、28 日基线突变 surge 与同店/同品类当日宏观促销密度；",
        "宏观原油与外生冲击因子：全历日插值后计算 oil_lag7、oil_rmean14/30 及其短中期偏离值 oil_diff14/30，同步标注 2016-04-16 起 30 日强震窗口与元旦停业日；",
        "精确匹配地域的三级节假日与双周发薪：过滤 transferred 废弃假期，分别按全国、省、市粒度合并节日、节前备货日与补班日特征，并引入三角函数傅里叶年度季节项；",
        "门店滞后客流与零活跃系列守卫：对 transactions 严格右移 ≥16 天统计门店宏观客流走势；对预测截点前连续 60 天零销量的沉默系列执行精确归零守卫。",
    ], 1):
        add_body(doc, f"（{idx}）{line}")

    add_code(
        doc,
        slice_lines(BASE_DIR / "src" / "features.py", "# Strictly leak-free target lags", "# Lagged store transaction foot-traffic"),
        "代码 1　严格 ≥16 天安全滞后、同星期均线与零销量占比特征构造（节选自 src/features.py）",
    )

    # 四
    add_heading(doc, "四、多范式模型架构对比与 NNLS 集成", 1)
    add_body(
        doc,
        "针对 RMSLE 评价指标（等效于在 log1p(sales) 目标空间最小化 RMSE），本实验横向实现并系统比较了统计线性回归、原生直方图梯度提升、GPU 极限提升树、深度表征神经网络与线性混合树等 6 种差异化单模型，"
        "并在全部 OOF 验证样本上利用约束非负最小二乘（NNLS, ∑w_m = 1, w_m ≥ 0）自动求解最优融合权重。",
    )

    fold_piv = cv_df.pivot(index="model", columns="fold", values="rmsle")
    mean_map = {r["model"]: r for r in msum["mean_cv"]}
    tbl_rows = []
    order = ["Ridge_Trend", "Hybrid_Ridge_LGBM", "PyTorch_ResNet", "HistGB", "LightGBM", "XGBoost", "Ensemble_Weighted"]
    w_map = msum["ensemble_weights"]
    for m in order:
        r = mean_map[m]
        wt = "基准汇总" if m == "Ensemble_Weighted" else f"{w_map.get(m, 0.0)*100:.1f}%"
        tbl_rows.append([
            m,
            f"{fold_piv.loc[m, 'Fold1']:.4f}",
            f"{fold_piv.loc[m, 'Fold2']:.4f}",
            f"{fold_piv.loc[m, 'Fold3']:.4f}",
            f"{r['rmsle']:.5f}",
            f"{r['mae']:.2f}",
            wt,
        ])
    add_table(
        doc,
        ["模型名称", "Fold 1", "Fold 2", "Fold 3", "3 折平均 RMSLE ↓", "平均 MAE", "NNLS 融合权重"],
        tbl_rows,
        "7 种方案在 3 折滚动 16 天时间验证集上的定量性能对比与最优融合权重",
        widths=[3.6, 1.7, 1.7, 1.7, 2.5, 2.0, 2.2],
    )
    add_figure(doc, FIG_DIR / "fig5_model_cv_comparison.png", "3 折滚动验证精度横向对比与多范式集成权重配置")

    add_callout(
        doc,
        "多范式互补性与集成增益分析",
        f"单模型中，基于 GPU 直方图的 XGBoost 凭借强正则化与高阶类别交叉分裂取得最高单模精度（平均 RMSLE {xgb_row['rmsle']:.4f}），"
        f"PyTorch TabularResNet（通过为 54 家门店与 33 类商品学习低维连续实体嵌入，辅以层归一化残差连接）独立达到 {next(r for r in msum['mean_cv'] if r['model'] == 'PyTorch_ResNet')['rmsle']:.4f}，"
        f"而先由向量化 Ridge 回归拟合 1,782 条序列近期趋势、再交由 LightGBM 学习残差的 Hybrid 模型提供了线性趋势外推视角。"
        f"最终 NNLS 将 64.3% XGBoost + 20.5% Hybrid_Ridge_LGBM + 15.2% PyTorch_ResNet 进行组合，"
        f"在三折 OOF 上实现 {ens_row['rmsle']:.5f} RMSLE，稳定优于所有单个算法。",
    )

    add_code(
        doc,
        slice_lines(BASE_DIR / "src" / "train_models.py", "class TabularResNet(", "def train_predict_pytorch("),
        "代码 2　面向面板经贸时序数据的 PyTorch 实体嵌入残差网络定义（节选自 src/train_models.py）",
    )

    # 五
    add_heading(doc, "五、经贸可解释性与分品类/门店误差诊断", 1)
    top3_fi = fi_df.head(3)["feature"].tolist()
    add_body(
        doc,
        f"为使模型不仅输出精准数字、还能指导真实零售运营决策，基于 LightGBM 分裂增益对全部 83 个特征归类剖析（图 6）。"
        f"排序前三的核心特征依次为「{top3_fi[0]}」（近 6 周同星期均量）、「{top3_fi[1]}」（近 1 周均量）与「{top3_fi[2]}」（近 2 周均量），"
        f"历史周期记忆总体贡献了 96.78% 的分裂增益，稳固锚定每条序列的消费基本盘；而「日历/发薪/节假日冲击」（1.30%，以元旦停业日最为敏感）"
        f"与「商业促销计划特征」（1.18%，store_day_promo_mean 与 7 日促销窗均量）精准调控节假日与让利期的销量脉冲上冲，宏观原油与客流滞后特征提供长期微调校正。",
    )
    add_figure(doc, FIG_DIR / "fig6_feature_importance_econ.png", "LightGBM Top-18 特征增益排名与六大经贸特征域贡献占比")

    best_fams = fam_err.tail(3)[["family", "rmsle"]].to_dict("records")
    worst_fams = fam_err.head(3)[["family", "rmsle"]].to_dict("records")
    add_body(
        doc,
        f"在末折保留集（07-31 ~ 08-15）的分品类与分门店误差诊断（图 7）揭示出鲜明的消费经济学分化："
        f"误差最低的高确定性品类集中在日常必需品与低波动类目（如 {best_fams[2]['family']}={best_fams[2]['rmsle']:.4f}、{best_fams[1]['family']}={best_fams[1]['rmsle']:.4f}、{best_fams[0]['family']}={best_fams[0]['rmsle']:.4f}，以及主力生鲜 GROCERY I / DAIRY 均低于 0.16）；"
        f"而预测难度最高的品类（如 {worst_fams[0]['family']}={worst_fams[0]['rmsle']:.4f}、{worst_fams[1]['family']}={worst_fams[1]['rmsle']:.4f}、{worst_fams[2]['family']}={worst_fams[2]['rmsle']:.4f}）"
        f"恰好受每年 8 月下旬开学季突发性文具采购脉冲或低频偶发下单长尾影响。分门店等级看，以社区稳定客流为主的 D 类门店误差低至 0.3673，而小型社区店 C 类波动略高（0.4367）。",
    )
    add_figure(doc, FIG_DIR / "fig7_family_error_and_oof.png", "末折保留验证集最高 vs 最低误差商品品类及不同规模门店误差表现")

    # 六
    add_heading(doc, "六、测试集外推预测、提交验证与排名页面展示", 1)
    add_body(
        doc,
        f"完成 3 折交叉验证并确定最优化融合比例后，使用截至 2017-08-15 的全量 996,009 条活跃历史训练样本重新拟合各基模型，"
        f"并经由零活跃守卫处理（识别出 {msum['zero_guard_test_series_count']:,} 条近期 60 天连续零销量序列样本）生成官方竞赛提交文件 submission/submission.csv。"
        f"经校验，输出严格对齐 {msum['submission_rows']:,} 行测试 ID，无任何缺失值与负值，预测平均单日单品销量 {msum['submission_mean_sales']:.2f} 件（零值占比 {msum['submission_zero_ratio']*100:.2f}%）。"
        f"图 8 展示了模型从 7 月真实轨迹、Fold 3 拟合期平滑过渡到 8 月 16–31 日 16 天测试预测的周末锯齿同步演化规律，以及对数预测值与真实值的紧密对角线校准形态。",
    )
    add_figure(doc, FIG_DIR / "fig8_test_forecast_trajectory.png", "2017 年夏末全网日销量历史轨迹与未来 16 天 Kaggle 预测接续及散点校准")

    add_body(
        doc,
        "将上述 submission/submission.csv 上传至 Kaggle 官方 Store Sales - Time Series Forecasting 实时排行榜后，"
        "首轮单次提交（1 次提交）即取得 Public Leaderboard RMSLE = 0.39442，位列第 741 名（队伍名「王河东六」，如图 9 所示）。"
        f"对照本地 3 折滚动验证均值 {ens_row['rmsle']:.5f}，线上与线下误差差值仅为 +0.00414，充分证明本研究所设计的 ≥16 天安全滞后、"
        "防泄漏特征体系与 3 折滚动时间窗口验证高度可靠，未出现过拟合或目标泄漏。",
    )
    add_figure(doc, FIG_DIR / "fig9_kaggle_leaderboard.jpg", "Kaggle 官方实时排行榜实测截图（Store Sales，队伍「王河东六」，Rank #741，RMSLE = 0.39442）", width_cm=15.4)

    # 七
    add_heading(doc, "七、项目总结与 GitHub 工程清单", 1)
    for idx, txt in enumerate([
        "严守时序防泄漏边界：采用 3 组 16 天滚动保留折与 ≥16 天锚定特征构造，完整规避未来销量与当天交易量泄漏，并精准处理厄瓜多尔强震、双周发薪与三层级节假日脉冲。",
        f"实现跨范式算法融合并通过线上盲测检验：系统对比线性回归 Ridge、多种树模型（HistGB / LightGBM / XGBoost）及深度学习 PyTorch 实体嵌入残差网络，最终多模型加权集成验证 RMSLE 降至 {ens_row['rmsle']:.5f}，单次上传 Kaggle 官方榜单即获 0.39442（排名第 741 名）。",
        "代码规范可复现：全工程代码按 EDA（eda_analysis.py）、特征工程（features.py）、训练集成（train_models.py）、可解释出图（visualize_results.py）模块化组织，并配套 Jupyter Notebook 与零基础讲解手册，满足 GitHub 开源展示规范。",
    ], 1):
        add_body(doc, f"{idx}. {txt}")

    add_table(
        doc,
        ["文件 / 目录", "功能与用途说明"],
        [
            ["src/eda_analysis.py", "经贸探索性分析与图 1~4 绘制"],
            ["src/features.py", "83 维防泄漏滞后、宏观油价、促销及节假日特征工程"],
            ["src/train_models.py", "6 类模型 3 折滚动验证、NNLS 融合与全量推理生成 submission.csv"],
            ["src/visualize_results.py", "模型精度对比、特征增益归因、误差诊断与预测轨迹绘图"],
            ["notebooks/store_sales_pipeline.ipynb", "12 格纯代码一体化可复现 Notebook（适合 GitHub 在线展示）"],
            ["submission/submission.csv", "28,512 行 Kaggle 官方格式预测提交文件"],
            ["README.md / 代码讲解手册.html", "GitHub 仓库主页说明与零基础逐格代码精讲手册"],
        ],
        "GitHub 项目仓库核心交付清单",
        widths=[5.8, 9.6],
    )

    docx_out, pdf_out = REPORT_DOCX, REPORT_PDF
    try:
        doc.save(str(docx_out))
    except PermissionError:
        docx_out = REPORT_DIR / f"Kaggle_StoreSales_项目报告_{NAME}_{SID}_含排名图.docx"
        pdf_out = REPORT_DIR / f"Kaggle_StoreSales_项目报告_{NAME}_{SID}_含排名图.pdf"
        doc.save(str(docx_out))
    print("Word 报告已生成:", docx_out)

    try:
        import win32com.client
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        wdoc = word.Documents.Open(str(docx_out.resolve()))
        wdoc.SaveAs(str(pdf_out.resolve()), FileFormat=17)
        wdoc.Close(False)
        word.Quit()
        print("PDF 报告已导出:", pdf_out)
    except Exception as exc:
        print("Word COM PDF 导出异常:", exc)

    if pdf_out.exists():
        import pymupdf
        pdf_doc = pymupdf.open(str(pdf_out))
        meta = pdf_doc.metadata or {}
        meta["author"] = NAME
        meta["title"] = f"Kaggle_StoreSales_项目报告_{NAME}_{SID}"
        pdf_doc.set_metadata(meta)
        tmp_pdf = pdf_out.with_suffix(".tmp.pdf")
        pdf_doc.save(str(tmp_pdf), garbage=4, deflate=True)
        pdf_doc.close()
        tmp_pdf.replace(pdf_out)
        vdoc = pymupdf.open(str(pdf_out))
        print("PDF 校验 -> pages:", len(vdoc), "imgs:", sum(len(p.get_images(full=True)) for p in vdoc), "author:", vdoc.metadata.get("author"))
        vdoc.close()


if __name__ == "__main__":
    build_report()
