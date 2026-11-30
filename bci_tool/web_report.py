"""Portable experiment records generated from the completed run."""

import csv
from html import escape
from io import BytesIO, StringIO
import json
from zipfile import ZIP_DEFLATED, ZipFile


def csv_bytes(rows: list[dict]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) else value
            for key, value in row.items()
        })
    return stream.getvalue().encode("utf-8-sig")


def report_html(report: dict) -> bytes:
    data, prep = report["data"], report["preprocessing"]
    props = [
        ("数据集", data["name"]), ("数据来源", data["source"]),
        ("输入规格", f"{data['fs']} Hz / {len(data['channels'])} 通道 / {data['trials']} 条试次"),
        ("信号处理", f"起点 {prep['start']:g} 秒 / 窗长 2 秒 / {prep['low']:g}–{prep['high']:g} Hz"),
        ("逐试次标准化", "已启用" if prep["standardize"] else "未启用"),
        ("验证方式", f"{report['split']} / {report['holdout']}"),
        ("训练与测试", f"{report['train_trials']} / {report['test_trials']} 条试次"),
        ("训练参数", f"{report['epochs']} 轮 / 随机种子 {report['seed']} / PyTorch {report['torch']}"),
    ]
    facts = "".join(f"<dt>{key}</dt><dd>{escape(str(val))}</dd>" for key, val in props)
    metrics, figure, matrices = [], [], []
    for row in report["metrics"]:
        model = escape(row["model"])
        ba = f"{row['balanced_accuracy']:.1%}"
        metrics.append(
            f"<tr><th>{model}</th><td>{row['accuracy']:.1%}</td><td>{ba}</td>"
            f"<td>{row['macro_f1']:.1%}</td><td>{row['inference_ms']:.3f}</td></tr>"
        )
        figure.append(f"<div class='bar'><span>{model}</span><meter max='1' value='{row['balanced_accuracy']}'></meter><b>{ba}</b></div>")
        (a, b), (c, d) = row["matrix"]
        matrices.append(
            f"<section><h3>{model}</h3><table><thead><tr><th>真实 / 预测</th>"
            f"<th>左手</th><th>右手</th></tr></thead><tbody>"
            f"<tr><th>左手</th><td>{a}</td><td>{b}</td></tr>"
            f"<tr><th>右手</th><td>{c}</td><td>{d}</td></tr></tbody></table></section>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BrainDecode AI 实验报告</title>
<style>
body{{margin:0;background:#f5f7fa;color:#192538;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:950px;margin:auto;background:white;padding:3rem;box-sizing:border-box}}
p{{color:#475569}} h1{{margin:.5rem 0}} h2{{margin:1.8rem 0 .7rem}}
dl{{display:grid;grid-template-columns:8rem 1fr;gap:.6rem;padding:1rem;background:#f5f7fa}}
dd{{margin:0;overflow-wrap:anywhere}} table{{width:100%;border-collapse:collapse}} th,td{{border:1px solid #dae2eb;text-align:left;padding:.55rem}} thead{{background:#edf3ff}}
.matrices{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}
.bar{{display:grid;grid-template-columns:8rem 1fr 4rem;gap:.8rem;align-items:center;margin:.5rem 0}}
meter{{width:100%;height:1.5rem}} @media(max-width:620px){{main{{padding:1rem}}.matrices{{grid-template-columns:1fr}}}}
@media print{{body{{background:white}}main{{padding:0}}section,table{{break-inside:avoid}}}}
</style></head><body><main>
<p>BrainDecode AI</p><h1>运动想象解码实验报告</h1><p>完成时间 {escape(report["completed"])}</p>
<h2>实验配置</h2><dl>{facts}</dl>
<h2>模型评测</h2><table><thead><tr><th>模型</th><th>准确率</th><th>平衡准确率</th><th>宏平均 F1</th><th>单试次耗时 / ms</th></tr></thead>
<tbody>{''.join(metrics)}</tbody></table>
<h2>平衡准确率比较</h2>{''.join(figure)}
<h2>混淆矩阵</h2><div class="matrices">{''.join(matrices)}</div>
<p>指标来自本次留出的测试集。推理耗时为预处理完成后的 CPU 单试次计算时间。</p>
</main></body></html>""".encode("utf-8")


def export_zip(report: dict, predictions: list[dict]) -> bytes:
    metrics = [{key: value for key, value in row.items() if key != "matrix"} for row in report["metrics"]]
    matrices = [
        {"model": row["model"], "true_label": label, "pred_left": values[0], "pred_right": values[1]}
        for row in report["metrics"] for label, values in zip(("左手", "右手"), row["matrix"])
    ]
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("report.html", report_html(report))
        archive.writestr("metrics.csv", csv_bytes(metrics))
        archive.writestr("predictions.csv", csv_bytes(predictions))
        archive.writestr("confusion_matrices.csv", csv_bytes(matrices))
        archive.writestr("run.json", json.dumps(report, ensure_ascii=False, indent=2))
    return buffer.getvalue()


def tuning_rows(run: dict) -> list[dict]:
    rows = []
    for fold in run["folds"]:
        tuning = fold.get("tuning")
        if tuning:
            for item in tuning["candidates"]:
                rows.append({
                    "holdout": fold["holdout"], "low_hz": item["low"], "high_hz": item["high"],
                    "epochs": item["epochs"], "inner_strategy": tuning["strategy"],
                    "inner_folds": len(tuning["splits"]), "mean_balanced_accuracy": item["mean_score"],
                    "selected": item == tuning["selected"],
                })
    return rows


def agent_report_html(run: dict) -> bytes:
    plan, decision, example = run["plan"], run["decision"], run["example"]
    rows = "".join(
        f"<tr><th>{escape(fold['holdout'])}</th><td>{fold['train_trials']}</td><td>{fold['test_trials']}</td>"
        f"<td>{fold['metrics'][0]['balanced_accuracy']:.1%}</td>"
        f"<td>{fold['metrics'][1]['balanced_accuracy']:.1%}</td></tr>"
        for fold in run["folds"]
    )
    steps = "".join(
        f"<li><strong>{escape(step['action'])}</strong>　{escape(step['message'])} "
        f"<small>{step['at_s']:g} 秒</small></li>" for step in run["trace"]
    )
    specimen = ""
    if example:
        specimen = (
            f"<h2>错分例</h2><p>{escape(example['subject'])} · {escape(example['block'])} · "
            f"源试次 {example['source_trial']}，真实标签 {escape(example['label'])}。"
            f"EEGNet 输出 {escape(example['eegnet'])}，CSP + LDA 输出 {escape(example['csp_lda'])}。</p>"
        )
    warnings = "".join(f"<p>{escape(message)}</p>" for message in run["warnings"])
    planning = ""
    if llm := run.get("llm"):
        planning = (
            f"<h2>大模型规划</h2><p>{escape(llm['model'])} · {escape(llm['tool'])} · {llm['elapsed_s']:g} 秒</p>"
            f"<p><strong>实验任务</strong>　{escape(llm['task'])}</p><p>{escape(llm['reason'])}</p>"
            f"<p>{escape(plan['goal'])} · {escape(plan['tuning_focus'])}</p>"
        )
    tuning = ""
    if searched := tuning_rows(run):
        scored = "".join(
            f"<tr><th>{escape(item['holdout'])}</th><td>{item['low_hz']:g}–{item['high_hz']:g} Hz</td>"
            f"<td>{item['epochs']}</td><td>{escape(item['inner_strategy'])} · {item['inner_folds']} 折</td>"
            f"<td>{item['mean_balanced_accuracy']:.1%}</td><td>{'已选' if item['selected'] else ''}</td></tr>"
            for item in searched
        )
        base = plan["preprocessing"]
        tuning = (
            "<h2>内层调参</h2><p>在各折训练数据内选择 EEGNet 参数，随后用该折留出组评测。"
            f"CSP + LDA 使用 {base['low']:g}–{base['high']:g} Hz 固定频段。内层试次索引可在 agent_run.json 中核对。</p>"
            "<table><thead><tr><th>外层留出</th><th>频段</th><th>训练轮数</th><th>内层验证</th>"
            f"<th>内层平衡准确率均值</th><th>选择</th></tr></thead><tbody>{scored}</tbody></table>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BrainDecode AI 实验智能体报告</title>
<style>
body{{margin:0;background:#f4f7fb;color:#17263a;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:930px;margin:auto;background:white;padding:clamp(1rem,5vw,3rem);box-sizing:border-box}}
table{{width:100%;border-collapse:collapse}} th,td{{border:1px solid #dae2eb;text-align:left;padding:.55rem}}
thead{{background:#edf3ff}} li{{margin:.4rem 0}} small{{color:#52627b}}
</style></head><body><main>
<h1>实验智能体报告</h1>
<p>{escape(plan['data']['name'])} · {escape(plan['goal'])} · {escape(plan['strategy'])}
· {len(run['folds'])} 折 · {run['test_trials']} 条留出试次</p>
{planning}
<h2>{escape(decision['title'])}</h2><p>{escape(decision['reason'])}</p>
<p>{escape(decision['next_action'])}</p><p>{escape(decision['rule'])}</p>{warnings}
<h2>逐组对照</h2><table><thead><tr><th>留出组</th><th>训练试次</th><th>测试试次</th>
<th>EEGNet 平衡准确率</th><th>CSP + LDA 平衡准确率</th></tr></thead><tbody>{rows}</tbody></table>
{tuning}{specimen}<h2>实际执行记录</h2><ol>{steps}</ol>
</main></body></html>""".encode("utf-8")


def agent_export_zip(run: dict, predictions: list[dict]) -> bytes:
    rows = [
        {
            "holdout": fold["holdout"], "train_trials": fold["train_trials"],
            "test_trials": fold["test_trials"], "shared_trials": fold["shared_trials"],
            **{key: value for key, value in metric.items() if key != "matrix"},
        }
        for fold in run["folds"] for metric in fold["metrics"]
    ]
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("agent_report.html", agent_report_html(run))
        archive.writestr("agent_run.json", json.dumps(run, ensure_ascii=False, indent=2))
        archive.writestr("fold_metrics.csv", csv_bytes(rows))
        archive.writestr("predictions.csv", csv_bytes(predictions))
        archive.writestr("trace.csv", csv_bytes(run["trace"]))
        if llm := run.get("llm"):
            archive.writestr("llm_plan.json", json.dumps(llm, ensure_ascii=False, indent=2))
        if searched := tuning_rows(run):
            archive.writestr("tuning_candidates.csv", csv_bytes(searched))
    return buffer.getvalue()
