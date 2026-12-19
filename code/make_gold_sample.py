# -*- coding: utf-8 -*-
"""Draw the 400-review gold-standard sample and build the blind annotation pack.

Protocol (Section 3.6):
    rating strata: 200 severe (1-2 stars), 50 mid (3 stars), 150 positive (4-5 stars)
    storefront:    300 Chinese, 100 United States (75/25 within each rating stratum)
    within cell:   half from the shortest quartile, half at random from the remainder
    one review per duplicate group; masked text; no rating, app, date or storefront shown
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "gold"
DIMS = [f"D{i}" for i in range(1, 9)]
ALLOC = {("severe", "cn"): 150, ("severe", "us"): 50,
         ("mid", "cn"): 38, ("mid", "us"): 12,
         ("positive", "cn"): 112, ("positive", "us"): 38}

PRIVACY = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?<!\d)\+?\d[\d\s-]{9,}\d(?!\d)"), "[PHONE]"),
]


def band(rating):
    return "severe" if rating <= 2 else ("mid" if rating == 3 else "positive")


def mask(text, app_name):
    text = text.replace("\u3000", " ").strip()
    if app_name:
        for name in {app_name, app_name.replace(" ", "")}:
            if len(name) >= 2:
                text = re.sub(re.escape(name), "[APP]", text, flags=re.I)
    for pat, rep in PRIVACY:
        text = pat.sub(rep, text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    rng = random.Random(20261214)
    OUT.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / "data_pet" / "reviews_clean.jsonl", encoding="utf-8")]
    df = pd.DataFrame(rows)
    df["band"] = df.rating.map(band)
    df["text_all"] = (df.title.fillna("") + " " + df.text.fillna("")).str.strip()
    df["len"] = df.text_all.str.len()
    df = df[df.len >= 2]
    df = df.drop_duplicates(subset="group", keep="first")

    picked = []
    for (b, s), k in ALLOC.items():
        cell = df[(df.band == b) & (df.storefront == s)].copy()
        cell = cell.sample(frac=1, random_state=rng.randint(1, 10 ** 6))
        q = cell.len.quantile(0.25)
        short = cell[cell.len <= q]
        rest = cell.drop(short.index)
        k_short = min(len(short), k // 2)
        take = short.head(k_short)
        k_rest = k - len(take)
        if len(rest) < k_rest:
            raise SystemExit(f"not enough reviews in cell {b}/{s}: need {k_rest}, have {len(rest)}")
        take = pd.concat([take, rest.head(k_rest)])
        picked.append(take.assign(stratum=f"{b}_{s}", is_short=take.index.isin(short.index)))
    sample = pd.concat(picked).sample(frac=1, random_state=7).reset_index(drop=True)
    sample["item_id"] = [f"G{i:03d}" for i in range(1, len(sample) + 1)]
    sample["blind_text"] = [mask(t, a) for t, a in zip(sample.text_all, sample.app_name)]

    sample[["item_id", "blind_text"]].rename(columns={"blind_text": "评论原文"}).to_csv(
        OUT / "gold_sample.csv", index=False, encoding="utf-8-sig")
    sample[["item_id", "review_id", "app_id", "app_name", "rating", "storefront",
            "segment", "date", "version", "group", "band", "stratum", "is_short", "len"]].to_csv(
        OUT / "gold_sample_meta.csv", index=False, encoding="utf-8-sig")

    for who in ("A", "B"):
        write_workbook(OUT / f"annotator_{who}.xlsx", sample)
    write_guidelines(OUT / "标注指南.docx")

    checks = {
        "n": len(sample),
        "unique_groups": int(sample.group.nunique()),
        "by_stratum": sample.stratum.value_counts().sort_index().to_dict(),
        "short_share": round(float(sample.is_short.mean()), 3),
        "median_len": int(sample.len.median()),
        "privacy_hits": int(sample.blind_text.str.contains(r"\[EMAIL\]|\[PHONE\]").sum()),
    }
    json.dump(checks, open(OUT / "sample_checks.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(checks, ensure_ascii=False, indent=1))


def _add_sheet(wb, title, chunk, first=False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = title
    head = (["编号", "评论原文"] + DIMS + [f"S{i}" for i in range(1, 9)] + ["弃权", "备注"])
    ws.append(head)
    fill = PatternFill("solid", fgColor="DDEBF7")
    for c in ws[1]:
        c.font = Font(bold=True, size=10)
        c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for _, r in chunk.iterrows():
        ws.append([r.item_id, r.blind_text] + [""] * 17)
    ws.freeze_panes = "C2"
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 95
    for i, col in enumerate(DIMS + [f"S{i}" for i in range(1, 9)] + ["弃权", "备注"], start=3):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = 8 if i < 20 else 14
    last = ws.max_row
    dv_pres = DataValidation(type="list", formula1='"0,1"', allow_blank=True,
                             error="请填 0 或 1", errorTitle="取值错误")
    dv_sev = DataValidation(type="list", formula1='"1,2,3,4"', allow_blank=True,
                            error="请填 1-4", errorTitle="取值错误")
    dv_abs = DataValidation(type="list", formula1='"0,1"', allow_blank=True,
                            error="请填 0 或 1", errorTitle="取值错误")
    for dv in (dv_pres, dv_sev, dv_abs):
        ws.add_data_validation(dv)
    for col in range(3, 11):
        L = ws.cell(row=1, column=col).column_letter
        dv_pres.add(f"{L}2:{L}{last}")
    for col in range(11, 19):
        L = ws.cell(row=1, column=col).column_letter
        dv_sev.add(f"{L}2:{L}{last}")
    dv_abs.add(f"S2:S{last}")
    for row in ws.iter_rows(min_row=2, max_row=last):
        row[1].alignment = Alignment(vertical="top", wrap_text=True)
        for c in row[2:]:
            c.alignment = Alignment(horizontal="center", vertical="top")
    return ws


def write_workbook(path, sample, size=100):
    wb = Workbook()
    n_batches = (len(sample) + size - 1) // size
    for i in range(n_batches):
        _add_sheet(wb, f"第{i + 1}批", sample.iloc[i * size:(i + 1) * size], first=(i == 0))

    ws2 = wb.create_sheet("填写说明")
    lines = [
        ("标注任务说明", True),
        (f"1. 工作簿含 {n_batches} 个批次表（第1批–第{n_batches}批），每批 100 条，编号 G001–G400。可任选批次顺序，建议一次完成一批；不要增删行或修改编号与原文。", False),
        ("2. 对每条评论判断 D1–D8 八个维度是否出现：出现填 1，未出现填 0。", False),
        ("3. 仅对出现的维度填写严重度档 S1–S8：1=偏好/外观损失；2=功能故障但有替代方案；3=功能故障且无替代方案；4=经济损失、数据丢失、照护义务落空或福利/安全事件。", False),
        ("4. 若整条评论没有任何可评估内容（如只有“好用”“垃圾”），弃权填 1；否则填 0。", False),
        ("5. 判断只依据评论字面，不查资料、不看星级/应用/日期，也不与另一位标注者讨论（裁决阶段除外）。", False),
        ("6. 评论中的 [APP]、[EMAIL]、[PHONE]、[MASKED] 是脱敏占位符，按原样理解。", False),
        ("7. 每批完成后保存；四个批次全部完成后回传原文件，不要另存为其他格式。", False),
        ("维度定义与边界案例见随附《标注指南》。", False),
    ]
    for i, (t, bold) in enumerate(lines, start=1):
        c = ws2.cell(row=i, column=1, value=t)
        c.font = Font(bold=bold, size=11 if bold else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws2.column_dimensions["A"].width = 120
    wb.save(path)


def write_guidelines(path):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(4)

    def h(text, level=1):
        p = doc.add_heading(text, level=level)
        for run in p.runs:
            run.font.name = "宋体"

    def para(text, bold=False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = bold
        p.paragraph_format.first_line_indent = Cm(0.74)
        return p

    t = doc.add_heading("宠物应用评论八维标注指南（金标准 v1.0）", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER

    h("一、任务与产出", 1)
    para("本任务为论文《Decoding Pet-Owner Voice in Pet-Care Apps》的人工金标准标注。您需要在 400 条真实应用商店评论上，独立判断八类问题是否出现，并为出现的类别选择严重度档。每条评论约 30–200 字，预计每小时可完成 40–60 条；可分多次完成，但请保持同一判断标准。")
    para("两位标注者各自独立完成同一份 400 条样本，互不查看对方结果。完成后由第三人（或作者）汇总分歧，逐条讨论裁决，形成最终金标准。")

    h("二、独立性与盲标", 1)
    para("工作簿只含评论编号与正文，不含星级、应用名称、日期与店面。请勿搜索原文或推断应用。判断依据仅为评论字面；评论常带情绪，请区分“骂得凶”与“问题严重”，严重度由后果决定，不由语气决定。")

    h("三、八个维度", 1)
    rows = [
        ("D1 可靠性与稳定性", "闪退、卡死、登录循环、同步失败、更新后无法打开。仅“慢”或“卡顿”而未影响完成任务时，按 D8 处理。"),
        ("D2 健康与兽医信息", "剂量错误、喂养或症状建议不安全、记录误读、缺少就医/急诊提示。评论只是在说宠物生病而未评价应用提供的信息，不算 D2。"),
        ("D3 服务履约", "已预约的美容、寄养、遛狗、托运、配送未执行、迟到、取消或做得很差。仅客服态度差属于 D8，不属于 D3；服务差且客服推诿时，D3 与 D8 可同时出现。"),
        ("D4 交易与支付", "重复扣款、退款失败、订阅陷阱、标价与实际收费不符、取消订阅后仍扣费。"),
        ("D5 设备连接", "喂食器、饮水机、摄像头、追踪器、猫砂盆的配网失败、离线、耗电异常、固件升级后失效。"),
        ("D6 数据、隐私与账号", "宠物记录丢失、账号无法注销、权限索取异常、数据共享、泄露、换机后数据不同步。"),
        ("D7 社区治理", "诈骗、非法繁育或动物买卖、用户间骚扰、有害信息未被处理。仅针对公司的辱骂不算 D7；平台对诈骗不作为时算 D7。"),
        ("D8 易用性、成本与价值", "广告、付费墙、价格贵、界面杂乱、强制注册、改版难用，以及客服不响应或态度恶劣。"),
    ]
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "维度"
    table.rows[0].cells[1].text = "定义与边界"
    for name, desc in rows:
        cells = table.add_row().cells
        cells[0].text = name
        cells[1].text = desc
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.font.name = "宋体"

    h("四、严重度四档", 1)
    para("严重度只对“出现的维度”填写，取 1–4 档。判断顺序：先看是否造成损失或照护义务落空（4 档），再看是否有替代方案（3 档 vs 2 档），最后才看是否只是偏好或外观（1 档）。")
    sev = [
        ("1", "偏好或外观损失", "不喜欢新界面、广告多、价格偏高但仍可用；问题不影响完成任务。"),
        ("2", "功能故障，有替代方案", "某功能失效，但可通过网页、电话、手动操作等替代；造成不便而未造成损失。"),
        ("3", "功能故障，无替代方案", "关键流程被阻断且无替代路径，例如无法预约、无法配对、无法登录，导致服务无法使用。"),
        ("4", "损失、照护落空或福利事件", "重复扣款/退款失败造成经济损失；记录或数据丢失；错过喂食、用药、就医；错误剂量或危险建议已经或可能伤害动物；诈骗造成财产损失。"),
    ]
    t2 = doc.add_table(rows=1, cols=3)
    t2.style = "Table Grid"
    for i, v in enumerate(("档", "含义", "典型情形")):
        t2.rows[0].cells[i].text = v
    for a, b, c in sev:
        cells = t2.add_row().cells
        cells[0].text = a
        cells[1].text = b
        cells[2].text = c
    for row in t2.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.font.name = "宋体"

    h("五、容易混淆的情形", 1)
    cases = [
        "“一打开就闪退，根本没法用”：D1，档 3（无替代方案）。若用户说“用网页版还能约”，则档 2。",
        "“预约了美容，人到了店却关门”：D3，档 4（照护安排落空）；若只是迟到半小时，档 2 或 3，视是否影响照护。",
        "“买了会员仍提示要付费”：D4，档 4（经济损失）；若只是价格贵但明码标价，D8，档 1。",
        "“喂食器连不上 Wi-Fi，猫饿了一天”：D5 档 4，同时 D1 可能不出现；不要因为“App 打不开”而重复计 D5。",
        "“换手机后两年的疫苗记录全没了”：D6，档 4。",
        "“评论区有人卖病狗，举报没人管”：D7，档 4。",
        "“客服三天不回，问题最后自己好了”：D8，档 2；若因此错过退款期限，D4 也可出现。",
        "“更新后字体太小，看着难受”：D8，档 1。",
        "整条只有“垃圾”“好用”或纯表情：弃权填 1，八个维度全填 0。",
        "一条评论同时讲闪退和退款：D1 与 D4 都填 1，各自给档，不要合并。",
    ]
    for c in cases:
        p = doc.add_paragraph(c, style="List Bullet")
        for r in p.runs:
            r.font.size = Pt(9.5)
            r.font.name = "宋体"

    h("六、操作步骤", 1)
    for s in [
        "打开 annotator_A.xlsx（或 B），工作簿含“第1批”至“第4批”四个表，每批 100 条，可任选顺序完成。",
        "D1–D8 列填 0 或 1；S1–S8 列仅在该维度为 1 时填 1–4，否则留空。",
        "弃权列：整条无可评估内容填 1，否则填 0。",
        "备注列可写疑点（例如“疑似 D3，但描述不完整”），不影响编码。",
        "每完成一批保存一次；四批全部完成后保留原文件名提交，不要另存为其他格式。",
    ]:
        p = doc.add_paragraph(s, style="List Number")
        for r in p.runs:
            r.font.size = Pt(9.5)
            r.font.name = "宋体"

    h("七、质量与一致性", 1)
    para("请在开始前通读本指南，并在前 10 条上自测：若发现同一情形在不同条目上给了不同档位，先回到第四、五节统一标准再继续。标注期间不要查看应用商店原文、不要参考模型输出。两位标注者的结果将用于计算 Cohen's κ（是否出现）与加权 κ（严重度档），分歧进入裁决表逐条讨论；裁决只依据评论原文与本指南，不依据模型输出。")
    para("如对某维度定义有根本分歧，请在备注中标注“定义疑问”并暂停该类条目，汇总后统一讨论，避免各自形成不同标准。")

    doc.save(path)


if __name__ == "__main__":
    main()
