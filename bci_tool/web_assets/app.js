"use strict";

const icons = {
  data: '<ellipse cx="12" cy="5.5" rx="7.5" ry="3"/><path d="M4.5 5.5v13c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-13M4.5 12c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3"/>',
  agent: '<circle cx="5" cy="7" r="2"/><circle cx="19" cy="7" r="2"/><circle cx="12" cy="19" r="2"/><path d="M7 7h10m-11 2 5 8m7-8-5 8"/>',
  signal: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M5.5 13h3l2-5 3 8 2-4h3"/>',
  decode: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2.5V6m6-3.5V6M9 18v3.5m6-3.5v3.5M2.5 9H6m-3.5 6H6m12-6h3.5M18 15h3.5m-11-5h3v4h-3z"/>',
  metrics: '<path d="M3 3v17.5h18M7 17v-4m5 4V9m5 8V5"/>',
  report: '<path d="M13.5 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M13 3v6h7M8 13h8m-8 4h5"/>',
  upload: '<path d="M12 16V4m-4 4 4-4 4 4M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  sample: '<path d="M8 3h8m-6 0v6l-5 8a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-8V3M8 14h8"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  play: '<path d="M8 4.5 20 12 8 19.5z"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4m-12 5v4h16v-4"/>',
};
const icon = (name) => `<svg class="svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const pages = {
  data: ["数据管理", "导入运动想象脑电，检查采样率、通道和试次标签。"],
  agent: ["实验智能体", "用自然语言提交实验任务，完成参数搜索、独立评测和结果导出。"],
  signal: ["信号处理", "配置分析窗口与频段，预览同一试次的处理前后波形。"],
  decode: ["AI 智能解码", "训练 EEGNet 与 CSP + LDA，并对留出试次进行左手 / 右手分类。"],
  metrics: ["模型评测", "在同一测试集上比较两种方法，检查指标、错分和计算耗时。"],
  report: ["实验报告", "保存本次运行的输入规格、处理参数、模型指标和逐条预测。"],
};
const $ = (selector) => document.querySelector(selector);
const view = $("#content");
const html = (value) => String(value).replace(/[&<>"']/g, (c) => (
  {"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]
));
const number = (value) => Number(value).toLocaleString("zh-CN", {maximumFractionDigits: 3});
const percent = (value) => `${(100 * value).toFixed(1)}%`;
let state = {data: null, prepared: null, job: {status: "idle", loss: []}, agent: {status: "idle"}, report: null, predictions: []};
let busy = "";
let poll = null;
let notice = null;
let signalRequest = 0;
let signal = null;
let preview = {channel: 0, trial: 0};
let prepOptions = {start: 0, low: 8, high: 30, standardize: false};
let trainOptions = {epochs: 12, holdout: ""};
let agentGoal = "grouped";
let agentTask = "";
const agentExamples = {
  joint: {
    label: "填入示例任务",
    task: "我想知道换一位受试者后还准不准。请给 EEGNet 自动找合适的滤波范围和训练轮数，然后与 CSP + LDA 对照。",
  },
  bands: {
    label: "仅调频段示例",
    task: "用这批脑电做左右手运动想象的跨受试者验证。固定训练轮数，只比较不同的带通频段。",
  },
  quick: {
    label: "快速试跑示例",
    task: "我想先看看左右手运动想象流程能否跑通。请快速跑一折，保持滤波频段不变，只搜索训练轮数。",
  },
};
let prediction = null;
let chartTimer;

function page() {
  const name = location.hash.slice(1);
  return Object.hasOwn(pages, name) ? name : "data";
}

function resetStudy() {
  const data = state.data;
  preview = {channel: Math.max(data.channels.indexOf("C3"), 0), trial: 0};
  prepOptions = state.prepared || {
    start: Math.min(.5, data.max_start), low: 8, high: Math.min(30, data.fs / 2 - 1),
    standardize: false,
  };
  trainOptions = {epochs: state.report?.epochs || 12, holdout: state.report?.holdout || data.holdouts.at(-1) || ""};
  signal = null;
  prediction = null;
  agentTask = state.agent.llm?.task || state.agent.task || "";
}

const executing = () => state.job.status === "running" || state.agent.status === "running";
const locked = () => Boolean(busy || executing());
const button = (text, action, symbol, primary = false, disabled = false) =>
  `<button class="button${primary ? " primary" : ""}" data-action="${action}" type="button"${disabled ? " disabled" : ""}>${icon(symbol)}${text}</button>`;
const link = (text, href, symbol, primary = false, extra = "") =>
  `<a class="button${primary ? " primary" : ""}" href="${href}" ${extra}>${icon(symbol)}${text}</a>`;
const panelHead = (title, note = "", actions = "") =>
  `<div class="panel-head"><div><h2>${title}</h2>${note ? `<p>${note}</p>` : ""}</div>${actions}</div>`;
const details = (items) =>
  `<dl class="task-details">${items.map(([key, value]) => `<div><dt>${key}</dt><dd>${html(value)}</dd></div>`).join("")}</dl>`;
const plot = (id, label, classes = "") =>
  `<div class="chart-frame ${classes}"><canvas id="${id}" role="img" aria-label="${label}"></canvas></div>`;
const placeholder = (symbol, title, description, action) =>
  `<section class="panel prompt-panel"><div class="tile-icon">${icon(symbol)}</div><h2>${title}</h2><p>${description}</p>${action}</section>`;

function nav() {
  const done = {
    data: state.data, agent: state.agent.status === "done", signal: state.prepared, decode: state.report,
    metrics: state.report, report: null,
  };
  $("#nav").innerHTML = Object.entries(pages).map(([name, [label]]) =>
    `<a class="nav-link" href="#${name}"${page() === name ? ' aria-current="page"' : ""}>${icon(name)}
    <span>${label}</span>${done[name] ? `<span class="nav-check" aria-label="已完成">${icon("check")}</span>` : ""}</a>`
  ).join("");
  $("#breadcrumb").textContent = pages[page()][0];
}

function signalControls() {
  return `<div class="signal-controls">
    <label class="field slim">通道<select id="channel" aria-label="脑电通道">
      ${state.data.channels.map((name, id) => `<option value="${id}"${id === preview.channel ? " selected" : ""}>${html(name)}</option>`).join("")}</select></label>
    <label class="field slim">试次<input id="trial" aria-label="预览试次" type="number" min="1" max="${state.data.trials}" value="${preview.trial + 1}"></label>
    <span class="field-note" id="trial-meta"></span></div>`;
}

function importHelp() {
  return `<details class="format"><summary>查看文件格式</summary>
  <p>MAT 支持 BCI IV 2a 的 AxxT 或带标签 AxxE 文件。</p>
  <p>NPZ 含 eeg（试次 × 通道 × 时间点）、fs 和 labels（0 为左手，1 为右手）。
  可附 channels、subjects 和 blocks。每条至少 2 秒，每类至少 5 条，单文件上限 64 MB。</p></details>`;
}

function dataPage() {
  const data = state.data;
  if (!data) {
    return placeholder("data", "导入一份脑电数据", "选择本机的 MAT 或 NPZ 文件，或载入公开数据开始体验。",
      button(busy === "sample" ? "正在读取公开数据…" : "载入公开示例", "sample", "sample", true, locked()) + importHelp());
  }
  const startActions = `<div class="row">${link("进入信号处理", "#signal", "signal")}
    ${link("交给智能体", "#agent", "agent", true)}</div>`;
  return `<section class="panel dataset-panel">
    <div class="dataset-top"><span class="tile-icon">${icon("data")}</span>
    <div><h2>${html(data.name)}</h2><p class="muted">${html(data.source)}</p></div>
    <span class="status-pill">${icon("check")} 已加载</span></div>
    <div class="stats">${[
      ["有效试次", data.trials, "条"], ["脑电通道", data.channels.length, "个"],
      ["采样率", data.fs, "Hz"], ["受试者", data.subjects, "名"],
    ].map(([name, value, unit]) => `<div class="stat"><span>${name}</span><strong>${number(value)}</strong><small>${unit}</small></div>`).join("")}</div>
    </section>
    <div class="grid-main">
      <section class="panel">
        ${panelHead("脑电信号预览", "来自当前数据集的原始试次")}
        ${signalControls()}${plot("raw-chart", "当前试次的原始脑电波形")}
        <div class="chart-note"><span>横轴为试次内时间</span>${startActions}</div>
      </section>
      <div class="stack aside-grid">
        <section class="panel">${panelHead("类别分布", "按原始标签统计")}
          <div class="distribution" aria-hidden="true"><span id="left-segment"></span><span id="right-segment"></span></div>
          <ul class="legend"><li><span class="swatch"></span>左手<strong>${number(data.class_counts[0])}</strong></li>
          <li><span class="swatch mint"></span>右手<strong>${number(data.class_counts[1])}</strong></li></ul>
        </section>
        <section class="panel">${panelHead("数据检查")}
          ${details([["标签", "左手 / 右手"], ["原始时窗", `${number(data.duration)} 秒`], ["推荐划分", data.split]])}
          ${importHelp()}
        </section>
      </div>
    </div>`;
}

function signalPage() {
  const data = state.data, ready = state.prepared;
  if (!data) {
    return placeholder("signal", "等待导入脑电数据", "导入数据后可选择时窗、频段和需要查看的通道。", link("前往数据管理", "#data", "data", true));
  }
  return `<div class="grid-main">
    <div class="stack">
      <section class="panel">${panelHead("处理前后波形", "切换通道与试次，横轴对应原始时窗内的位置。")}
        ${signalControls()}
        <div class="stack"><div><h3>原始信号</h3>${plot("raw-chart", "处理前的脑电波形", "compact")}</div>
        <div><h3>处理后</h3>${ready ? plot("filtered-chart", "预处理后的脑电波形", "compact")
          : '<div class="small-box fine empty-wave">运行预处理后显示实际波形。</div>'}</div></div>
        ${ready ? `<div class="chart-note"><span>${number(ready.low)}–${number(ready.high)} Hz · 从 ${number(ready.start)} 秒起取 2 秒</span>
          ${link("进入 AI 智能解码", "#decode", "decode", true)}</div>` : ""}
      </section>
    </div>
    <section class="panel">
      ${panelHead("预处理参数", "四阶 Butterworth 零相位带通")}
      <form id="prep-form" class="form">
        <label class="field">窗口起点 / 秒<input name="start" type="number" min="0" max="${data.max_start}" step="any" value="${prepOptions.start}" required></label>
        <p class="field-note">分析窗固定为 2 秒。可用起点为 0–${number(data.max_start)} 秒。</p>
        <div class="field-grid">
          <label class="field">低截止 / Hz<input name="low" type="number" min=".01" step="any" value="${prepOptions.low}" required></label>
          <label class="field">高截止 / Hz<input name="high" type="number" min=".02" step="any" value="${prepOptions.high}" required></label>
        </div>
        <label class="check-field"><input name="standardize" type="checkbox"${prepOptions.standardize ? " checked" : ""}>逐试次按通道标准化</label>
        <button class="button primary wide" type="submit"${locked() ? " disabled" : ""}>${icon("signal")}${busy === "prepare" ? "正在计算…" : "运行预处理"}</button>
        ${ready ? '<span class="status-pill">处理结果已更新</span>' : ""}
      </form>
    </section></div>`;
}

function decodePage() {
  const job = state.job;
  if (!state.prepared) {
    return placeholder("decode", "等待信号预处理", "先确定脑电时窗和频段，再训练运动想象分类模型。", link("前往信号处理", "#signal", "signal", true));
  }
  const data = state.data;
  const running = job.status === "running";
  const status = running ? `训练中 · 第 ${job.epoch} / ${job.epochs} 轮`
    : job.status === "done" ? "训练与评测已完成" : job.status === "error" ? "训练失败" : "待运行";
  const result = state.report;
  return `<div class="grid-main">
    <div class="stack">
      <section class="panel">
        ${panelHead("训练过程", "轻量时空卷积网络 · 交叉熵损失 · CPU",
          `<span class="status-pill${result ? "" : " neutral"}">${status}</span>`)}
        ${job.epochs ? `<progress class="progress" value="${job.epoch}" max="${job.epochs}" aria-label="神经网络训练进度"></progress>` : ""}
        ${job.error ? `<p class="notice">${html(job.error)}</p>` : ""}
        ${job.loss.length ? plot("loss-chart", "EEGNet 每轮训练损失", "compact")
          : '<div class="small-box fine">开始训练后显示本次运行的损失曲线。</div>'}
        ${result ? `<div class="chart-note"><span>训练 ${result.train_trials} 条 · 测试 ${result.test_trials} 条 · ${result.elapsed_s.toFixed(1)} 秒</span>
          ${link("查看模型评测", "#metrics", "metrics", true)}</div>` : ""}
      </section>
      ${result ? `<section class="panel">${panelHead("真实试次预测", "用本次训练的模型对单条留出试次推理。")}
        <form id="predict-form" class="row align-end">
          <label class="field">测试试次<select name="trial" aria-label="待预测的测试试次">
          ${state.predictions.map((item) => `<option value="${item.trial}"${prediction?.trial === item.trial ? " selected" : ""}>${html(item.subject)} · ${html(item.block)} · 试次 ${item.source_trial}</option>`).join("")}</select></label>
          <label class="field">推理模型<select name="model" aria-label="推理模型">
            <option>EEGNet</option><option${prediction?.model === "CSP + LDA" ? " selected" : ""}>CSP + LDA</option>
          </select></label>
          <button type="submit" class="button"${locked() ? " disabled" : ""}>${icon("play")} ${busy === "predict" ? "正在推理…" : "预测选中试次"}</button>
        </form>
        ${prediction ? `<div class="model-result" role="status"><strong>${html(prediction.prediction)}</strong>
          <span>${html(prediction.model)} · 模型分数 ${percent(Math.max(...prediction.scores))}</span>
          <p>原始标签 ${html(prediction.truth)} · ${prediction.truth === prediction.prediction ? "预测一致" : "出现错分"}</p></div>` : ""}
      </section>` : ""}
    </div>
    <section class="panel">${panelHead("训练设置", "两种模型使用同一留出数据。")}
      <form id="train-form" class="form">
        ${details([["分类模型", "EEGNet"], ["对照基线", "CSP + LDA"], ["划分策略", data.split]])}
        ${data.split === "试次分层留出" ? '<p class="notice">数据缺少分组编号。该划分用于检查同组试次，无法检验跨被试表现。</p>' : ""}
        <label class="field">留出测试<select name="holdout" required${running ? " disabled" : ""}>
          ${data.holdouts.map((group) => `<option${group === trainOptions.holdout ? " selected" : ""} value="${html(group)}">${html(group)}</option>`).join("")}</select></label>
        ${data.holdouts.length ? "" : '<p class="notice">无可用留出组。训练组与测试组均须包含左右手标签。</p>'}
        <label class="field">训练轮数<input name="epochs" type="number" min="1" max="30" value="${trainOptions.epochs}" required${running ? " disabled" : ""}></label>
        <button class="button primary wide" type="submit"${locked() || !data.holdouts.length ? " disabled" : ""}>${icon("play")} ${running ? "正在训练…" : "开始训练"}</button>
      </form></section>
  </div>`;
}

function metricsTable(report) {
  return `<div class="table-scroll"><table><thead><tr><th>模型</th><th>准确率</th><th>平衡准确率</th><th>宏平均 F1</th><th>推理 / ms</th></tr></thead><tbody>
  ${report.metrics.map((row) => `<tr><th>${html(row.model)}</th><td>${percent(row.accuracy)}</td><td>${percent(row.balanced_accuracy)}</td><td>${percent(row.macro_f1)}</td><td>${row.inference_ms.toFixed(3)}</td></tr>`).join("")}</tbody></table></div>`;
}

function metricPage() {
  const report = state.report;
  if (!report) {
    return placeholder("metrics", "等待模型训练完成", "完成训练后，这里显示本次测试集的指标、对比图和混淆矩阵。",
      link("前往 AI 智能解码", "#decode", "decode", true));
  }
  const model = report.metrics[0];
  return `<div class="kpis">${[
    ["EEGNet 准确率", percent(model.accuracy)], ["EEGNet 平衡准确率", percent(model.balanced_accuracy)],
    ["EEGNet 宏平均 F1", percent(model.macro_f1)], ["测试试次", number(report.test_trials)],
  ].map(([name, value]) => `<div class="panel kpi"><span>${name}</span><strong>${value}</strong></div>`).join("")}</div>
  <div class="stack">
    <section class="panel">
      ${panelHead("模型指标对比", `${html(report.split)} · ${html(report.holdout)} · 单次实验`, button("保存图表", "save-chart", "download"))}
      ${plot("metric-chart", "EEGNet 与 CSP 加 LDA 的测试指标柱状图", "eval")}
      ${metricsTable(report)}
    </section>
    <div class="grid-two">${report.metrics.map((row) => `<section class="panel">${panelHead(`${html(row.model)} 混淆矩阵`, "行是真实标签，列是预测标签。")}
      <table class="matrix"><thead><tr><th></th><th>左手</th><th>右手</th></tr></thead><tbody>
      ${row.matrix.map((counts, index) => `<tr><th>${["左手","右手"][index]}</th>
        ${counts.map((count, col) => `<td class="${index === col ? "good" : "bad"}">${count}</td>`).join("")}</tr>`).join("")}</tbody></table></section>`).join("")}</div>
    <section class="panel">${panelHead("逐试次预测", `预览测试集前 ${Math.min(8, state.predictions.length)} 条记录`,
      link("下载预测 CSV", "/api/predictions.csv", "download", false, "download"))}
    <div class="table-scroll"><table><thead><tr><th>受试者</th><th>记录块</th><th>源试次</th><th>真实标签</th><th>EEGNet</th><th>CSP + LDA</th></tr></thead>
    <tbody>${state.predictions.slice(0, 8).map((trial) => `<tr>${["subject", "block", "source_trial", "label", "eegnet", "csp_lda"]
      .map((key) => `<td>${html(trial[key])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>
  </div>`;
}

function reportPage() {
  const report = state.report;
  const agentLink = state.agent.status === "done" ? link("查看智能体证据", "#agent", "agent") : "";
  if (!report) {
    return placeholder("report", "手动实验报告", "完成训练与评测后，可以保存报告、混淆矩阵和逐试次预测。",
      `<div class="row center-row">${link("前往 AI 智能解码", "#decode", "decode", true)}${agentLink}</div>`);
  }
  const prep = report.preprocessing;
  return `<div class="grid-main">
    <div class="stack">
      <section class="panel">${panelHead("本次实验", html(new Date(report.completed).toLocaleString("zh-CN")))}
        ${details([["数据集", report.data.name], ["任务", "运动想象 · 左手 / 右手"],
        ["分组", `${report.split} · ${report.holdout}`], ["训练与测试", `${report.train_trials} / ${report.test_trials} 条`],
        ["分析窗口", `${prep.start}–${prep.start + 2} 秒`],
        ["信号处理", `${prep.low}–${prep.high} Hz · ${prep.standardize ? "标准化" : "去均值"}`],
        ["训练配置", `${report.epochs} 轮 · 随机种子 ${report.seed}`]])}
      </section>
      <section class="panel">${panelHead("模型结果")}${metricsTable(report)}</section>
    </div>
    <section class="panel">${panelHead("导出内容")}
      <ul class="file-list">${[
        ["report.html", "可离线打开的图表和实验说明"], ["metrics.csv", "模型指标"],
        ["predictions.csv", "逐试次预测及原始标签"], ["confusion_matrices.csv", "两种模型的混淆计数"],
        ["run.json", "输入规格、分组和运行参数"],
      ].map(([name, description]) => `<li>${icon("report")}<div><b>${name}</b><span class="fine">${description}</span></div></li>`).join("")}</ul>
      <div class="stack">${link("下载实验包", "/api/export", "download", true, "download")}
        ${link("打开报告", "/api/report", "report", false, 'target="_blank" rel="noopener"')}${agentLink}</div>
    </section></div>`;
}

function agentForms(model, running) {
  const presets = `<form id="agent-form" class="row align-end">
    <label class="field">实验目标<select name="goal"${locked() ? " disabled" : ""}>
      <option value="grouped"${agentGoal === "grouped" ? " selected" : ""}>分组验证</option>
      <option value="quick"${agentGoal === "quick" ? " selected" : ""}>快速检查</option>
    </select></label>
    <button class="button${model ? "" : " primary"}" type="submit"${locked() ? " disabled" : ""}>
      ${icon("play")}运行预设
    </button>
  </form>`;
  if (!model) return `<p class="muted agent-launch">使用 <code>Start-BrainDecode-LLM.cmd</code> 启动自然语言模式。</p>${presets}`;
  return `<form id="agent-task-form" class="agent-task-form">
    <label class="field" for="agent-task">实验任务</label>
    <textarea id="agent-task" name="task" rows="3" maxlength="400" required${locked() ? " disabled" : ""}
      placeholder="描述你的验证目标和想调的参数">${html(agentTask)}</textarea>
    <div class="row">
      <button class="button primary" type="submit"${locked() ? " disabled" : ""}>${icon("play")}${running ? "正在运行…" : "规划并运行"}</button>
      ${Object.entries(agentExamples).map(([key, example]) =>
        `<button class="button" type="button" data-action="agent-sample" data-example="${key}"${locked() ? " disabled" : ""}>${example.label}</button>`
      ).join("")}
    </div>
  </form><details class="format"><summary>使用预设模式</summary>${presets}</details>`;
}

function agentProgress(agent) {
  if (agent.status !== "running") return "";
  const {stage, plan, current} = agent;
  if (stage === "planning") return `<section class="panel" role="status">${panelHead("大模型正在规划", "读取数据摘要，选择验证与调参范围。")}</section>`;
  if (!current) return "";
  const tuning = stage === "tuning";
  const max = tuning ? plan.candidates.length : agent.fold_epochs;
  const done = tuning ? agent.done_candidates : agent.epoch;
  return `<section class="panel" role="status">
    ${panelHead(tuning ? "内层调参进度" : "外层评测进度",
      `第 ${current} / ${plan.holdouts.length} 折 · ${done} / ${max} ${tuning ? "组候选" : "轮训练"}`)}
    <progress class="progress" aria-label="当前折的实验进度" value="${done}" max="${max}"></progress>
  </section>`;
}

function tuningPanel(folds) {
  const tuned = folds.filter((fold) => fold.tuning);
  if (!tuned.length) return "";
  const rows = tuned.flatMap(({holdout, tuning}) => tuning.candidates.map((item) => {
    const selected = item.low === tuning.selected.low && item.high === tuning.selected.high && item.epochs === tuning.selected.epochs;
    return `<tr${selected ? ' class="tuning-selected"' : ""}><th>${html(holdout)}</th>
      <td>${item.low}–${item.high} Hz</td><td>${item.epochs} 轮</td>
      <td>${html(tuning.strategy)} · ${tuning.splits.length} 折</td>
      <td>${percent(item.mean_score)}</td><td>${selected ? "已选" : ""}</td></tr>`;
  }));
  return `<section class="panel">
    ${panelHead("自动调参", "每个外层测试组的配置由该折训练数据的内层平衡准确率决定。")}
    <div class="table-scroll"><table><thead><tr><th>外层留出</th><th>频段</th><th>训练轮数</th>
      <th>内层验证</th><th>内层均值</th><th>选择</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>
  </section>`;
}

function agentPage() {
  if (!state.data) {
    return placeholder("agent", "等待脑电数据", "载入公开示例或导入 EEG 后，可交给智能体进行验证。",
      link("前往数据管理", "#data", "data", true));
  }
  const {data, agent, agent_model: model} = state;
  const {plan, status, llm, decision, folds = [], trace = [], example, warnings = []} = agent;
  const running = status === "running";
  const statusName = {running: "正在执行", blocked: "待修正输入", clarify: "待明确任务", error: "运行未完成"}[status];
  const scope = plan ? `${plan.strategy} · ${plan.holdouts.length} 折 · ${plan.tuning_focus ? "内层自动调参" : `每折 ${plan.epochs} 轮`}`
    : `${data.split} · ${data.holdouts.length} 个可用分组`;
  return `<div class="stack">
    <section class="panel agent-controls">
      <div class="agent-source-row"><div class="agent-source"><span class="tile-icon">${icon("agent")}</span><div>
        <h2>${html(data.name)}</h2>
        <p class="muted">${number(data.trials)} 条试次 · ${data.subjects} 名受试者 · ${html(scope)}</p>
      </div></div>${model ? `<span class="status-pill neutral agent-model-label">${html(model)} · 本地模型</span>` : ""}</div>
      ${agentForms(model, running)}
    </section>
    ${llm ? `<section class="panel agent-planning">
      ${panelHead(status === "clarify" ? "请补充实验任务" : "大模型规划", `${html(llm.model)} · ${number(llm.elapsed_s)} 秒`)}
      <p>${html(llm.reason)}</p>
      ${plan ? details([["调用工具", "嵌套验证"], ["验证目标", plan.goal], ["调参范围", plan.tuning_focus]]) : ""}
    </section>` : ""}
    ${agentProgress(agent)}
    ${agent.error ? `<p class="notice" role="alert">${html(agent.error)}</p>` : ""}
    ${decision ? `<section class="panel">
      ${panelHead("复核建议", `${folds.length} 折 · ${number(agent.test_trials)} 条留出试次 · ${number(agent.elapsed_s)} 秒`,
        '<span class="status-pill">实验完成</span>')}
      <div class="agent-decision">
        <h3>${html(decision.title)}</h3><p>${html(decision.reason)}</p><p>${html(decision.next_action)}</p>
        <details class="format"><summary>查看判断规则</summary><p>${html(decision.rule)}</p></details>
      </div>
      <div class="agent-models">${decision.models.map((model) => `<div><span>${html(model.model)}</span>
        <strong>${percent(model.balanced_accuracy)}</strong><small>各折平衡准确率均值</small></div>`).join("")}</div>
      <div class="row">${link("下载证据包", "/api/agent/export", "download", true, "download")}
        ${link("打开智能体报告", "/api/agent/report", "report", false, 'target="_blank" rel="noopener"')}</div>
    </section>` : ""}
    ${warnings.map((message) => `<p class="notice">${html(message)}</p>`).join("")}
    ${tuningPanel(folds)}
    ${folds.length ? `<section class="panel">
      ${panelHead("逐组模型对照", plan?.tuning_focus
        ? `两种模型在同一外层留出组评估。CSP + LDA 使用 ${plan.preprocessing.low}–${plan.preprocessing.high} Hz 固定频段。`
        : "同一折内，两种模型使用相同的训练和测试试次。")}
      <div class="table-scroll"><table><thead><tr><th>留出组</th><th>训练 / 测试</th>
        <th>EEGNet 平衡准确率</th><th>CSP + LDA 平衡准确率</th><th>试次重叠</th>
      </tr></thead><tbody>${folds.map((fold) => `<tr><th>${html(fold.holdout)}</th>
        <td>${fold.train_trials} / ${fold.test_trials}</td><td>${percent(fold.metrics[0].balanced_accuracy)}</td>
        <td>${percent(fold.metrics[1].balanced_accuracy)}</td><td>${fold.shared_trials} 条</td></tr>`).join("")}
      </tbody></table></div></section>` : ""}
    ${example ? `<section class="panel">
      ${panelHead("可复查的错分", `${html(example.subject)} · ${html(example.block)} · 源试次 ${example.source_trial}`,
        button("查看原始波形", "agent-trial", "signal"))}
      ${details([["真实标签", example.label], ["EEGNet", example.eegnet], ["CSP + LDA", example.csp_lda]])}
    </section>` : ""}
    <section class="panel">
      ${panelHead("执行记录", "", statusName ? `<span class="status-pill neutral">${statusName}</span>` : "")}
      ${trace.length ? `<ol class="agent-steps">${trace.map(({action, message, at_s}) =>
        `<li><div><b>${html(action)}</b><p>${html(message)}</p></div><time>${number(at_s)} 秒</time></li>`).join("")}</ol>`
        : '<p class="muted">运行后可检查分组决策、处理参数和每折模型输出。</p>'}
    </section>
  </div>`;
}

function render() {
  nav();
  const key = page();
  const [title, subtitle] = pages[key];
  const actions = key === "data" ? `<div class="row">
    ${button(busy === "sample" ? "正在读取示例…" : "载入公开示例", "sample", "sample", false, locked())}
    ${button(busy === "upload" ? "正在导入…" : "导入 EEG 文件", "upload", "upload", true, locked())}</div>` : "";
  const panels = {data: dataPage, agent: agentPage, signal: signalPage, decode: decodePage, metrics: metricPage, report: reportPage};
  view.innerHTML = `<header class="page-head"><div><h1>${title}</h1><p>${subtitle}</p></div>${actions}</header>${panels[key]()}`;
  if ($("#left-segment")) {
    $("#left-segment").style.flex = state.data.class_counts[0];
    $("#right-segment").style.flex = state.data.class_counts[1];
  }
  if (signal && $("#trial-meta")) {
    $("#trial-meta").textContent = `${signal.subject} · ${signal.label}`;
  }
  requestAnimationFrame(drawCharts);
}

async function request(path, args = {}) {
  const response = await fetch(path, args);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败，请重试。");
  return result;
}

function post(path, body = {}) {
  return request(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
}

function toast(message, error = false) {
  clearTimeout(notice);
  const element = $("#toast");
  element.classList.toggle("error", error);
  element.textContent = message;
  element.hidden = false;
  notice = setTimeout(() => { element.hidden = true; }, error ? 6500 : 3400);
}

async function loadSignal() {
  if (!$("#raw-chart")) return;
  const token = ++signalRequest;
  try {
    const result = await request(`/api/signal?trial=${preview.trial}&channel=${preview.channel}`);
    if (token !== signalRequest || !$("#raw-chart")) return;
    signal = result;
    $("#trial-meta").textContent = `${signal.subject} · ${signal.label}`;
    drawCharts();
  } catch (error) {
    if (token === signalRequest) toast(error.message, true);
  }
}

async function changeWorkspace(label, operation, completed) {
  if (locked()) return;
  busy = label;
  render();
  try {
    const result = await operation();
    completed(result);
  } catch (error) {
    toast(error.message, true);
  } finally {
    busy = "";
    render();
    loadSignal();
    schedulePoll();
  }
}

function schedulePoll() {
  clearTimeout(poll);
  if (!executing()) return;
  const attended = state.agent.status === "running" ? "agent" : "job";
  poll = setTimeout(async () => {
    try {
      state = await request("/api/state");
      if (state[attended].status === "done") {
        toast(attended === "agent" ? "智能体已完成评测与复核。" : "训练完成，评测结果已生成。");
      }
      if (state[attended].status === "error") toast(state[attended].error, true);
      render();
    } catch (error) {
      toast(error.message, true);
    }
    schedulePoll();
  }, 650);
}

view.addEventListener("click", (event) => {
  const target = event.target.closest("[data-action]");
  const action = target?.dataset.action;
  if (action === "upload") $("#eeg-file").click();
  if (action === "agent-sample") {
    agentTask = agentExamples[target.dataset.example].task;
    $("#agent-task").value = agentTask;
    $("#agent-task").focus();
  }
  if (action === "agent-trial" && state.agent.example) {
    preview.trial = state.agent.example.trial;
    signal = null;
    location.hash = "data";
  }
  if (action === "sample") changeWorkspace("sample", () => post("/api/sample"), (result) => {
    state = result;
    resetStudy();
    toast("公开示例已载入。");
  });
  if (action === "save-chart") {
    $("#metric-chart").toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "BrainDecodeAI-model-comparison.png";
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
});

$("#eeg-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  if (!/\.(mat|npz)$/i.test(file.name) || file.size > 64 * 1024 * 1024) {
    toast("请选择不超过 64 MB 的 MAT 或 NPZ 文件。", true);
    return;
  }
  changeWorkspace("upload", () => request("/api/upload", {
    method: "POST",
    headers: {"Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name)},
    body: file,
  }), (result) => {
    state = result;
    resetStudy();
    toast("文件已读取并通过数据检查。");
  });
});

view.addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = new FormData(event.target);
  if (event.target.id === "agent-task-form") {
    agentTask = fields.get("task").trim();
    changeWorkspace("agent", () => post("/api/agent/run", {task: agentTask}), (result) => { state = result; });
  } else if (event.target.id === "agent-form") {
    agentGoal = fields.get("goal");
    changeWorkspace("agent", () => post("/api/agent/run", {goal: agentGoal}), (result) => { state = result; });
  } else if (event.target.id === "prep-form") {
    prepOptions = {
      start: Number(fields.get("start")), low: Number(fields.get("low")),
      high: Number(fields.get("high")), standardize: fields.has("standardize"),
    };
    changeWorkspace("prepare", () => post("/api/prepare", prepOptions), (result) => {
      state = result;
      prepOptions = state.prepared;
      signal = null;
      prediction = null;
      toast("预处理已应用到全部试次。");
    });
  } else if (event.target.id === "train-form") {
    trainOptions = {epochs: Number(fields.get("epochs")), holdout: fields.get("holdout")};
    changeWorkspace("train", () => post("/api/train", trainOptions), (result) => {
      state = result;
      prediction = null;
    });
  } else if (event.target.id === "predict-form") {
    const trial = Number(fields.get("trial"));
    const model = fields.get("model");
    changeWorkspace("predict", () => post("/api/predict", {trial, model}), (result) => { prediction = result; });
  }
});

view.addEventListener("input", (event) => {
  if (event.target.id === "agent-task") agentTask = event.target.value;
});

view.addEventListener("change", (event) => {
  if (event.target.form?.id === "agent-form" && event.target.name === "goal") {
    agentGoal = event.target.value;
  } else if (event.target.id === "channel") {
    preview.channel = Number(event.target.value);
    loadSignal();
  } else if (event.target.id === "trial") {
    const index = Number(event.target.value);
    if (!Number.isInteger(index) || index < 1 || index > state.data.trials) {
      event.target.value = preview.trial + 1;
      toast("请输入有效试次编号。", true);
      return;
    }
    preview.trial = index - 1;
    loadSignal();
  }
});

function canvasContext(id) {
  const canvas = document.getElementById(id);
  if (!canvas) return null;
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 40 || height < 40) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#fcfdff";
  ctx.fillRect(0, 0, width, height);
  ctx.font = '12px "Segoe UI", "Microsoft YaHei", sans-serif';
  return {ctx, width, height, left: 52, right: width - 18, top: 31, bottom: height - 33};
}

function axes(plot, xTicks, yTicks, xLabel, yLabel) {
  const {ctx, left, right, top, bottom} = plot;
  ctx.fillStyle = "#586c89";
  ctx.textAlign = "left";
  ctx.fillText(yLabel, left, 17);
  ctx.textAlign = "right";
  ctx.fillText(xLabel, right, bottom + 28);
  for (let i = 0; i < yTicks.length; i++) {
    const y = top + (bottom - top) * i / (yTicks.length - 1);
    ctx.strokeStyle = "#e6ecf4";
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillText(yTicks[i], left - 8, y + 4);
  }
  ctx.textAlign = "center";
  xTicks.forEach((text, i) => ctx.fillText(text, left + (right - left) * i / Math.max(xTicks.length - 1, 1), bottom + 17));
}

function lineChart(id, points, color, xLabel, yLabel, xRange) {
  const plot = canvasContext(id);
  if (!plot || !points.length) return;
  const {ctx, left, right, top, bottom} = plot;
  const y = points.map((point) => point[1]);
  const margin = Math.max(1e-5, (Math.max(...y) - Math.min(...y)) * .12);
  const max = Math.max(...y) + margin;
  const min = Math.min(...y) - margin;
  const [first, last] = xRange ?? [points[0][0], points.at(-1)[0]];
  const span = last - first || 1;
  axes(plot, Array.from({length: 5}, (_, i) => number(first + span * i / 4)),
    Array.from({length: 5}, (_, i) => {
      const value = max - (max - min) * i / 4;
      return Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(max - min < .3 ? 3 : 1);
    }), xLabel, yLabel);
  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip();
  ctx.beginPath();
  for (const [i, [t, value]] of points.entries()) {
    const px = left + (t - first) / span * (right - left);
    const py = bottom - (value - min) / (max - min) * (bottom - top);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.lineWidth = 1.65;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.restore();
}

function modelChart() {
  const plot = canvasContext("metric-chart");
  if (!plot || !state.report) return;
  const {ctx, left, right, top, bottom} = plot;
  axes(plot, [], ["100%", "75%", "50%", "25%", "0%"], "", "测试集得分");
  const fields = [["accuracy", "准确率"], ["balanced_accuracy", "平衡准确率"], ["macro_f1", "宏平均 F1"]];
  const colors = ["#235ce1", "#138472"];
  const width = Math.min(45, (right - left) / 13);
  fields.forEach(([key, label], index) => {
    const x = left + (right - left) * (index + .5) / fields.length;
    state.report.metrics.forEach((row, i) => {
      const score = row[key];
      const h = score * (bottom - top);
      const bx = x + (i - 1) * (width + 4);
      ctx.fillStyle = colors[i];
      ctx.fillRect(bx, bottom - h, width, h);
      if (right - left > 345) {
        ctx.textAlign = "center";
        ctx.fillText(percent(score), bx + width / 2, bottom - h - 5);
      }
    });
    ctx.fillStyle = "#455b77";
    ctx.textAlign = "center";
    ctx.fillText(label, x, bottom + 19);
  });
  state.report.metrics.forEach((row, index) => {
    const x = right - 171 + index * 80;
    ctx.fillStyle = colors[index];
    ctx.fillRect(x, 9, 9, 9);
    ctx.textAlign = "left";
    ctx.fillText(row.model, x + 13, 18);
  });
}

function drawCharts() {
  if (signal && state.data) {
    lineChart("raw-chart", signal.raw, "#235ce1", "秒", "原始幅值", [0, state.data.duration]);
    lineChart("filtered-chart", signal.filtered, "#068371", "秒",
      signal.standardized ? "标准化幅值" : "处理后幅值", [0, state.data.duration]);
  }
  if (state.job.loss.length) {
    lineChart("loss-chart", state.job.loss.map((loss, i) => [i + 1, loss]),
      "#235ce1", "训练轮", "交叉熵损失", [1, Math.max(2, state.job.epochs)]);
  }
  modelChart();
}

window.addEventListener("resize", () => {
  clearTimeout(chartTimer);
  chartTimer = setTimeout(drawCharts, 80);
});
window.addEventListener("hashchange", () => {
  render();
  loadSignal();
});

async function start() {
  try {
    state = await request("/api/state");
    if (state.data) resetStudy();
    render();
    loadSignal();
    schedulePoll();
  } catch (error) {
    view.innerHTML = `<div class="notice" role="alert">无法连接实验后端。请确认 BrainDecode AI 本地程序正在运行。${html(error.message)}</div>`;
  }
}

start();
