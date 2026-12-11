"use strict";
const $ = selector => document.querySelector(selector);
const data = JSON.parse($("#content").textContent);
const api = data.api;
const names = Object.keys(api);
const escapeHTML = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const groups = [
  ["eneuro.base", "张量与自动微分", "构造 Tensor，计算梯度与控制计算图。", "cube"],
  ["eneuro.base.functions", "函数式算子", "激活、池化、张量变换和数值运算。", "fx"],
  ["eneuro.nn", "神经网络", "组合网络层，初始化参数，构建经典模型。", "layers"],
  ["eneuro.nn.loss", "损失函数", "为分类、回归和多标签任务选择目标。", "chart"],
  ["eneuro.nn.optim", "优化器", "使用 SGD、动量法或 Adam 更新参数。", "tune"],
  ["eneuro.data", "数据加载与变换", "准备数据集，批量采样与图像增强。", "data"],
  ["eneuro.train", "训练与评估", "运行训练循环，设置早停，统计分类指标。", "play"],
  ["eneuro.agent", "Agent 自动调参", "定义搜索空间，执行试验，筛选配置。", "network"],
  ["eneuro.utils", "模型与工具", "保存权重、迁移模型、注册钩子与可视化。", "box"],
  ["eneuro.ao", "计算图优化", "跟踪前向图，融合算子，应用混合精度与量化。", "flow"],
  ["eneuro.explainability", "模型可解释性", "用 Grad-CAM 和引导反向传播定位关键区域。", "eye"],
  ["eneuro.distributed", "分布式训练", "启动单机多进程 PS 或 Ring 同步训练。", "network"],
  ["eneuro.profiling", "性能分析", "记录训练阶段耗时与系统资源使用情况。", "chart"],
  ["eneuro.base.cuda", "CUDA 后端", "切换后端，检查内核调用和设备支持情况。", "chip"],
  ["eneuro.utils.dev_memory", "显存管理", "管理设备缓冲区、内存池与异步拷贝。", "data"],
  ["eneuro.utils.cuda_ops", "CUDA 动态库", "通过指针与预编译的 CUDA 算子交互。", "chip"],
  ["eneuro.global_config", "特征图显示", "控制 OpenCV 特征图窗口，查看首批图像。", "eye"],
  ["serving", "推理服务", "本地预测、启动推理服务和发送批量请求。", "box"],
  ["http", "HTTP 接口", "使用 Web 管理服务和在线推理接口。", "link"]
];
const guides = [
  ["overview", "文档概览", "book"], ["installation", "安装与环境", "download"],
  ["quickstart", "快速开始", "play"], ["training-example", "完整训练示例", "code"],
  ["faq", "常见问题", "help"]
];
const byId = Object.fromEntries(groups.map(([id, title, desc, icon]) => [id, {id, title, desc, icon, list: []}]));
const prefixes = Object.keys(byId).sort((a, b) => b.length - a.length);
for (const name of names) {
  const item = api[name];
  item.group = item.kind === "HTTP" ? "http" : prefixes.find(id => name.startsWith(id + "."));
  item.short = item.kind === "HTTP" ? item.signature : name.slice(item.group.length + 1);
  byId[item.group].list.push(name);
}
const legacy = {
  "base-module": "eneuro.base", "tensor-ops": "eneuro.base.Tensor", "core-features": "api-reference",
  "nn-module": "eneuro.nn", "nn-modules": "eneuro.nn", "data-module": "eneuro.data",
  "data-loading": "eneuro.data.DataLoader", "model-training": "eneuro.train.Trainer",
  "train-module": "eneuro.train", "utils-module": "eneuro.utils", "explainability-module": "eneuro.explainability",
  "gradcam-example": "eneuro.explainability.GradCAM", "lenet-example": "eneuro.nn.LeNet", examples: "training-example"
};
const moduleLink = (key, label) => `<a href="#${encodeURIComponent(key)}">${escapeHTML(label)}</a>`;
const icon = name => `<canvas width="48" height="48" data-icon="${name}" aria-hidden="true"></canvas>`;
const arrow = '<span class="arrow" aria-hidden="true">→</span>';
const paths = {
  book: "M3 4Q8 3 12 6Q16 3 21 4V19Q16 18 12 21Q8 18 3 19ZM12 6V21",
  download: "M12 3V15M7 10L12 15L17 10M3 15V20H21V15",
  play: "M5 3L21 12L5 21Z", code: "M7 6L2 12L7 18M17 6L22 12L17 18M14 3L10 21",
  help: "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M9 9C9 5 16 5 15 10Q15 11 12 13V14M12 17V17.3",
  cube: "M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22",
  layers: "M2 7L12 2L22 7L12 12ZM2 12L12 17L22 12M2 17L12 22L22 17",
  chart: "M3 3V21H22M6 15L11 9L15 13L21 5",
  tune: "M3 6H7M11 6H21M3 12H14M18 12H21M3 18H8M12 18H21M7 4H11V8H7ZM14 10H18V14H14ZM8 16H12V20H8Z",
  data: "M3 6C3 1 21 1 21 6C21 11 3 11 3 6V18C3 23 21 23 21 18V6M3 12C3 17 21 17 21 12",
  network: "M10 3H14V7H10ZM3 16H7V20H3ZM17 16H21V20H17ZM12 7V11M5 16V11H19V16",
  box: "M3 4H21V9H3ZM5 9V20H19V9M10 13H14",
  flow: "M3 3H9V9H3ZM15 15H21V21H15ZM6 9V18H15M9 6H18V15",
  eye: "M2 12Q12-3 22 12Q12 27 2 12ZM15 12A3 3 0 1 1 9 12A3 3 0 1 1 15 12",
  chip: "M5 5H19V19H5ZM9 9H15V15H9ZM9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22",
  link: "M10 7L13 4A5 5 0 0 1 20 11L16 15M8 9L4 13A5 5 0 0 0 11 20L14 17M8 16L16 8",
  fx: "M3 20Q7 23 8 16L10 7Q11 1 15 4M5 10H13M14 12L21 20M21 12L14 20"
};
function drawIcons() {
  for (const node of document.querySelectorAll("[data-icon]")) {
    const ctx = node.getContext("2d");
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, 24, 24);
    ctx.strokeStyle = getComputedStyle(node).color;
    ctx.lineWidth = 1.7;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.stroke(new Path2D(paths[node.dataset.icon]));
  }
}

// A layered network with projected feature planes and weighted connections.
function drawNetwork() {
  const canvas = $("#network");
  if (!canvas || !canvas.offsetWidth) return;
  const ctx = canvas.getContext("2d");
  const dark = document.documentElement.classList.contains("dark");
  const w = canvas.width = canvas.offsetWidth * 2;
  const h = canvas.height = canvas.offsetHeight * 2;
  const scale = Math.min(w / 430, h / 248);
  ctx.translate(w/2, h/2);
  ctx.scale(scale, scale);
  function line(points, color, width = 1, fill = "") {
    ctx.beginPath();
    points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  function dot(x, y, radius, fill) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2*Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
  }
  for (let y=-10; y<=10; y++) {
    for (let x=-17; x<=17; x++) {
      const fade = 1 - (x/17)**2 - (y/10)**2;
      if (fade > 0) dot(13*x, 12*y, .95, `rgba(94,137,224,${fade*.42})`);
    }
  }
  const planes = [
    [-138, 15, 3, 5, 21, "28,145,223"], [-52,-5,4,6,22,"42,112,249"],
    [48, 2, 3, 5, 23, "77,90,236"], [139,-8,1,3,26,"82,79,222"]
  ];
  let previous = [];
  for (const [x, y, cols, rows, step, rgb] of planes) {
    const point = (i,j) => [x + (i-(cols-1)/2)*step*.78, y + (j-(rows-1)/2)*step - (i-(cols-1)/2)*step*.42];
    const current = [];
    for (let i=0; i<cols; i++) for (let j=0; j<rows; j++) current.push(point(i,j));
    previous.forEach((p,i) => current.forEach((q,j) => {
      if ((i*13 + j*7) % 6 === 0 || (cols === 1 && (i+j)%3 === 0)) {
        line([p,q], `rgba(66,118,233,${dark ? 0.40 : 0.27})`, .85);
      }
    }));
    const corners = [point(-.64,-.63),point(cols-.36,-.63),point(cols-.36,rows-.37),point(-.64,rows-.37),point(-.64,-.63)];
    const panel = ctx.createLinearGradient(x-40,y-60,x+40,y+60);
    panel.addColorStop(0, `rgba(${rgb},.07)`);
    panel.addColorStop(1, `rgba(${rgb},.23)`);
    line(corners.map(([a,b]) => [a-5,b-3]), `rgba(${rgb},.28)`, 1);
    line(corners, `rgba(${rgb},.72)`, 1.25, panel);
    for (let i=0; i<cols; i++) line([point(i,0), point(i,rows-1)], `rgba(${rgb},.35)`, .8);
    for (let j=0; j<rows; j++) line([point(0,j), point(cols-1,j)], `rgba(${rgb},.36)`, .8);
    current.forEach(([a,b],i) => {
      const radius = cols === 1 ? 5 : 3.6;
      dot(a,b,radius+1.3,dark ? "#1e2e51" : "#fff");
      dot(a,b,radius,`rgb(${rgb})`);
      if (i%4 === 0) dot(a,b,radius-1.2,dark ? "#91c4ff" : "#dcefff");
    });
    previous = current;
  }
}

function highlight(source) {
  const pattern = /("""[\s\S]*?"""|#[^\n]*|[rf]?"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:from|import|as|def|return|for|in|if|else|elif|is|not|and|or|with|class|raise|try|except|pass|True|False|None|lambda|while|yield|break|continue)\b|\b\d+(?:\.\d*)?(?:e[+-]?\d+)?\b|\b[A-Za-z_]\w*(?=\())/g;
  let cursor = 0, html = "";
  for (const m of source.matchAll(pattern)) {
    const token = m[0];
    const kind = token.startsWith("#") ? "comment" : /["']/.test(token) ? "str" :
      /^\d/.test(token) ? "num" : source[m.index + token.length] === "(" ? "fn" : "kw";
    html += escapeHTML(source.slice(cursor, m.index)) + `<span class="${kind}">${escapeHTML(token)}</span>`;
    cursor = m.index + token.length;
  }
  return html + escapeHTML(source.slice(cursor));
}
const copyButton = '<button class="copy" title="复制代码" aria-label="复制代码"><i class="copy-icon"></i><span>复制</span></button>';
function codeBlock(source, label = "Python", tabs = "") {
  const colored = label === "PowerShell" || label === "运行输出" ? escapeHTML(source) : highlight(source);
  const lines = colored.split("\n").map((line, i) => `<span class="ln" aria-hidden="true">${i+1}</span>${line}`);
  return `<div class="block"><div class="block-head ${tabs ? "tabs" : ""}">${tabs || label}${copyButton}</div><pre><code>${lines.join("\n")}</code></pre></div>`;
}
function quick(index = 0) {
  const tabs = data.quick.map(([label], i) => `<button data-tab="${i}" aria-pressed="${index === i}" class="${index === i ? "active" : ""}">${label}</button>`);
  const [, example, note] = data.quick[index];
  return codeBlock(example, "Python", "<div>" + tabs.join("") + "</div>") + `<p class="note">${note}</p>`;
}
function tiles(list) {
  return `<div class="grid">${list.map(([id, title, desc, symbol]) => `<a class="tile" href="#${id}"><strong>${icon(symbol)}${title}${arrow}</strong><p>${desc}</p></a>`).join("")}</div>`;
}
const setup = String.raw`python -m pip install -r .\requirements.txt
$env:PYTHONPATH = (Resolve-Path .\code).Path
python -c "import eneuro; print(eneuro.__version__)"`;
const introCode = `<div class="section-title" id="quickstart"><h2>快速开始</h2><a class="inline" href="#installation">配置 Python 环境 ↗</a></div><div id="quick">${quick()}</div>`;
function home() {
  return `<div><section class="hero"><div class="intro">
    <h1>EnNeuro 使用文档</h1>
    <p>EnNeuro 是一个轻量级深度学习框架。用 Python 搭建神经网络、训练模型，或让 Agent 自动搜索超参数。</p>
    <div class="actions"><a class="primary" href="#quickstart">快速开始 ${arrow}</a><a class="secondary" href="#training-example">完整训练示例</a></div></div>
    <canvas id="network" aria-hidden="true"></canvas></section>${introCode}
    <div class="section-title"><h2>常用模块</h2><a href="#api-reference">全部 API ${arrow}</a></div>
    ${tiles([groups[0],groups[2],groups[5],groups[6],groups[7],groups[8]])}</div>`;
}
function crumbs(...items) {
  return `<div class="crumb"><a href="#overview">文档</a>${items.map(item => `<span>/</span>${item}`).join("")}</div>`;
}
function reading(body) {
  return `<div class="reading"><article>${body}</article><aside class="side-index" aria-label="本页目录"></aside></div>`;
}
function install() {
  return reading(`${crumbs("安装与环境")}<h1>安装与环境</h1>
    <p class="lead">以下命令从项目根目录运行。示例已在 Windows、PowerShell 7 和 Python 3.12 上验证。</p>
    <h2>准备 Python 环境</h2><p>使用 Python 3.10 或更高版本。项目的 Python 包位于 <code>code</code> 目录，安装依赖后在当前终端设置模块路径。</p>
    ${codeBlock(setup, "PowerShell")}
    <p>最后一行应打印 <code>${data.version}</code>。打开新终端时，重新执行设置 <code>PYTHONPATH</code> 的一行即可。完整训练脚本会自动定位项目中的 <code>code</code> 目录。</p>
    <h2>验证 CPU 前向传播</h2>
    ${codeBlock('from eneuro import nn\nfrom eneuro.base import Tensor\n\nlayer = nn.Linear(3, in_size=2)\nprint(layer(Tensor([[1., 2.]])).shape)  # (1, 3)')}
    <h2>可选的 GPU 支持</h2><p>在有兼容 NVIDIA 驱动的环境中安装项目的 CUDA 依赖，并确认后端可用。若当前 CUDA 版本过新引发驱动 API 报错，可在当前 PowerShell 会话切换到本机已安装的 12.6。</p>
    ${codeBlock(String.raw`python -m pip install -r .\requirements-cuda.txt
python -c "from eneuro.base import cuda; print(cuda.is_available('cupy'))"`, "PowerShell")}
    ${codeBlock(String.raw`$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH`, "PowerShell")}
    ${codeBlock('from eneuro import nn\nfrom eneuro.base import Tensor, cuda\n\nif cuda.is_available("cupy"):\n    model = nn.Linear(3, in_size=2).to("cuda")\n    x = Tensor([[1., 2.]], device="cuda")\n    print(model(x).device)')}
    <p><a href="#eneuro.base.cuda">查看 CUDA 后端</a>　<a href="#quickstart">回到快速开始 →</a></p>`);
}


function modePanel(mode) {
  const direct = mode === "direct";
  const buttons = [["direct", "直接配置"], ["agent", "Agent 搜索配置"]].map(([key,label]) =>
    `<button class="${key === mode ? "active" : ""}" aria-pressed="${key === mode}" data-mode="${key}">${label}</button>`);
  const config = direct ? 'config = {"lr": 0.01, "batch_size": 32, "optimizer": "adam"}' : data.sections.search;
  const command = `python .\\doc\\html\\train_example.py --mode ${mode} --epochs 8${direct ? "" : " --trials 4"}`;
  return `<div class="modes">${buttons.join("")}</div>
    <p>${direct ? '在 main 中直接指定 Adam、学习率 0.01 和批量大小 32。训练 8 轮，每轮更新 10 次。' :
      '把单次训练封装为 objective。<a href="#eneuro.agent.SearchSpace">SearchSpace</a> 在对数尺度上采样学习率，批量大小从 16 和 32 中选，优化器从 SGD 和 Adam 中选。<a href="#eneuro.agent.AutoMLAgent">AutoMLAgent</a> 默认执行随机搜索，4 次试验各训练 8 轮。每次返回验证集交叉熵，选择损失最小的配置。'}</p>
    ${codeBlock(config)}<p>在项目根目录运行以下命令。可用 <code>--output</code> 指定保存目录。</p>${codeBlock(command,"PowerShell")}
    <p>默认权重文件为 <code>artifacts/doc_example/${mode}.npz</code>。${direct ? "" : "搜索完成后，脚本用 best_config 重新训练一个新模型，再保存权重。"}</p>`;
}
let trainingMode = "direct";
function tutorial(mode) {
  return reading(`${crumbs("完整训练示例")}<h1>从零训练一个三分类模型</h1>
    <p class="lead">用同一个小型网络比较直接配置与 Agent 搜索。示例在 CPU 上生成数据，训练、保存权重，并在新模型中加载权重完成测试。</p>
    <div class="actions"><a href="#training-example/full" class="primary">查看完整脚本 ↓</a><button class="secondary" data-download>下载 train_example.py</button></div>
    <h2>准备数据与模型</h2>
    <p>先按<a href="#installation">安装指南</a>准备依赖。仓库自带 <code>doc/html/train_example.py</code>。下载后也可以放回该目录，脚本会从这里定位项目根目录。</p>
    <p>固定随机种子，从 3 个二维高斯分布各采样 160 个点。打乱后使用 320 个样本训练、80 个样本选择配置，最后 80 个样本只用于测试。</p>
    ${codeBlock(data.sections.build_model)}
    <p><a href="#eneuro.nn.Sequential">Sequential</a> 将两个全连接层和 ReLU 串联。输入形状为 <code>(N, 2)</code>，输出是 <code>(N, 3)</code> 的原始分数，标签是一维整数索引。</p>
    <h2 id="config">选择配置方式</h2><div id="mode">${modePanel(mode)}</div>
    <h2>执行训练循环</h2>
    <p>每次试验重新构造模型和优化器，固定初始化与各轮样本顺序。每个批次依次清除梯度、计算交叉熵、反向传播并更新权重。</p>
    ${codeBlock(data.sections.train)}
    <h2>验证与独立测试</h2><p>评估时同时进入推理模式和无梯度模式。通过 <a href="#eneuro.utils.model_state.model_state_dict">model_state_dict</a> 导出权重，再调用 <a href="#eneuro.utils.model_state.load_model_state_dict">load_model_state_dict</a> 加载到新实例。测试集只评估最终恢复出的模型。</p>
    ${codeBlock(data.sections.evaluate)}
    <p>以下为本机 CPU 使用默认种子和 8 轮训练的一次运行结果。Agent 选中 Adam，学习率约为 0.011535，批量大小为 32。</p>
    <table><thead><tr><th>配置</th><th>验证损失</th><th>测试损失</th><th>测试准确率</th></tr></thead>
      <tbody><tr><td>直接配置</td><td>0.1218</td><td>0.1328</td><td>96.25%</td></tr>
      <tr><td>Agent 搜索</td><td>0.1183</td><td>0.1342</td><td>96.25%</td></tr></tbody></table>
    <p>这次搜索降低了验证损失，测试集上两种配置都正确分类了 77 个样本。测试损失略高，说明验证集上的改善未必能延续到新数据。</p>
    <h2 id="full">完整训练脚本</h2><p>两种模式共用下面的文件。<code>--mode direct</code> 使用固定配置，<code>--mode agent</code> 使用搜索结果。<code>--epochs</code> 指定每次训练的轮数，<code>--trials</code> 指定搜索次数。</p>
    ${codeBlock(data.script.trimEnd(), "train_example.py")}
    <button class="secondary" data-download>下载 train_example.py ↓</button>`);
}
function faq() {
  return reading(`${crumbs("常见问题")}<h1>常见问题</h1>
    <h2>找不到 eneuro 模块</h2><p>在仓库根目录设置 <code>PYTHONPATH</code> 指向 <code>code</code>。确认安装依赖和执行脚本使用同一个 Python 解释器。<a href="#installation">查看完整命令</a>。</p>
    <h2>输入图像和标签该用什么形状？</h2><p>图像增强通常接受 HWC 图像。卷积模型则接受 NCHW 批次。送入网络前可按下例调换轴。单标签分类中，每个样本对应一个整数类别索引。</p>
    ${codeBlock('import numpy as np\nfrom eneuro.base import Tensor\n\nimage = np.zeros((28, 28, 3), np.uint8)\nx = Tensor(image.transpose(2, 0, 1)[None].astype(np.float32) / 255)\nprint(x.shape)  # (1, 3, 28, 28)')}
    <h2>为什么第一层的权重为空？</h2><p>省略 <code>in_size</code> 或 <code>in_channels</code> 时，部分层在首次前向时推断形状。先传入一批样本，再查看或保存权重。<a href="#eneuro.nn.Linear">查看 Linear</a>。</p>
    <h2>如何切换到推理模式？</h2><p>同时使用 <a href="#eneuro.base.Config.test_mode">Config.test_mode()</a> 和 <a href="#eneuro.base.Config.no_grad">Config.no_grad()</a>。前者切换 Dropout 与 BatchNorm 的行为，后者暂停记录计算图。</p>
    <h2>均值与求和出现 dtype 错误</h2><p>当前版本中 <code>Tensor.mean</code>、<code>F.mean</code>、<code>F.sum</code> 和 <code>F.average</code> 在 NumPy 路径把 keepdims 作为 dtype 传入。请显式传 <code>keepdims=None</code>，需要保留单维时用 <code>reshape</code> 调整形状。<a href="#eneuro.base.Tensor.mean">查看示例</a>。</p>
    <h2>如何让 Agent 优化准确率？</h2><p>搜索器选择 objective 最小的配置。将验证准确率换算为 <code>1 - accuracy</code>，再将原值保存在 metrics 中。<a href="#eneuro.agent.TrialResult">查看 TrialResult</a>。</p>`);
}
function reference() {
  return `<div>${crumbs("API 参考")}<h1>API 参考</h1><p class="lead">按模块浏览 ${names.length} 个条目，或按 Ctrl K 搜索名称与中文说明。每个条目包含调用方式和示例。</p>
    <h2>模型开发与训练</h2>${tiles(groups.slice(0,9))}
    <h2>优化与性能</h2>${tiles(groups.slice(9,-2))}
    <h2>服务与部署</h2>${tiles(groups.slice(-2))}</div>`;
}
function rows(list) {
  return `<div>${list.map(key => `<a class="row" href="#${encodeURIComponent(key)}"><span class="name">${escapeHTML(api[key].short)}</span><span>${escapeHTML(api[key].usage.split("。")[0])}</span></a>`).join("")}</div>`;
}
function modulePage(group) {
  const lists = new Map();
  for (const key of group.list) {
    const item = api[key];
    let section = item.kind;
    if (item.kind === "HTTP") section = key.startsWith("web_server.") ? "Web 管理服务" : "Serving 推理服务";
    else if (item.short.includes(".")) section = item.short.split(".")[0];
    if (!lists.has(section)) lists.set(section, []);
    lists.get(section).push(key);
  }
  const sections = [...lists].map(([label, list]) => {
    let before = "";
    if (group.id === "http") before = codeBlock(data.start[list[0].split(".")[0]], "PowerShell");
    return `<h2>${label}</h2>${before}${rows(list)}`;
  });
  return reading(`${crumbs('<a href="#api-reference">API 参考</a>',group.title)}
    <h1>${group.title}</h1><p class="lead">${group.desc}</p>
    <p>${group.id === "http" ? "从项目根目录启动对应服务，再在另一个终端执行请求示例。" : `<code>${group.id}</code>`}　${group.list.length} 个条目</p>${sections.join("")}`);
}
const hints = {
  out_size:"输出特征数，决定结果矩阵的列数。", in_size:"输入特征数，省略时在第一次前向中推断。",
  nobias:"设为 True 可禁用偏置。", weight_init:"权重初始化方案，例如 kaiming_normal 或 xavier_uniform。",
  in_channels:"输入特征图的通道数。", out_channels:"输出特征图的通道数。", kernel_size:"卷积或池化窗口的高宽，可传整数或二元组。",
  stride:"相邻窗口之间的步幅。", pad:"空间维度两侧的填充大小。", dilation:"核元素之间的采样间隔。",
  groups:"分组数量，输入与输出通道数应能被该值整除。", depthwise:"按输入通道分组，启用时显式指定 in_channels。",
  num_classes:"分类任务中的类别总数。", num_features:"参与归一化的特征通道数。", fc_output_sizes:"各全连接层的输出宽度序列，末项是最终输出宽度。",
  activation:"用于隐藏层的激活函数。", layers:"按前向顺序传入的层或可调用函数。", dtype:"计算或存储使用的元素类型。",
  requires_grad:"是否标记为需要梯度，用于优化器参数筛选。", device:"设备名称，如 cpu 或 cuda。", axis:"参与运算的轴编号。",
  retain_grad:"设为 True 时保留中间节点的梯度。", create_graph:"控制反向计算期间是否开启计算图记录。",
  batch_size:"每批样本数量。", shuffle:"开始新一轮迭代时随机打乱顺序。", drop_last:"是否跳过小于指定批量的最后一批。",
  dataset:"可按下标读取样本和标签的数据集。", transform:"作用于单个输入样本的函数。", target_transform:"作用于单个标签的函数。",
  num_workers:"并发读取线程数，0 表示同步读取。", prefetch_factor:"每个后台线程预取的批次数。",
  params:"模型参数列表，可通过 model.get_params_list() 取得。", lr:"优化器每次更新采用的学习率。",
  l1_lambda:"L1 正则化系数。", l2_lambda:"L2 正则化系数。", beta1:"一阶矩的指数衰减系数。", beta2:"二阶矩的指数衰减系数。",
  eps:"参与除法或归一化的数值稳定项。", epochs:"训练轮数。", train_loader:"提供训练批次的加载器。", val_loader:"每轮结束时使用的验证加载器。",
  loss_fn:"接收模型输出和目标值、返回损失张量的可调用对象。", optimizer:"负责更新模型参数的优化器。", enable_early_stop:"是否启用基于验证指标的提前停止。",
  on_batch_end:"每批完成后调用的回调函数。", on_epoch_end:"每轮结束时接收指标的回调。", on_train_end:"训练结束时接收汇总信息的回调。",
  start_epoch:"从该轮的下标开始，直到 epochs 之前。", verbose:"是否输出详细进度。", seed:"用于复现采样或初始化的随机种子。",
  n_trials:"总试验预算，包含执行失败的试验。", search_space:"限定学习率、批量和优化器候选的 SearchSpace 实例。",
  logger:"接收试验事件的日志记录器。", pruner:"试验剪枝策略，用于提前结束表现较差的候选。",
  expert_advisor:"根据已有实验报告给出候选建议的顾问。", record_progress:"是否记录训练期间的中间指标。",
  objective:"供搜索器最小化的数值。", metrics:"附加指标字典，例如验证准确率。", gp_kernel:"高斯过程使用的核名称。",
  world_size:"同步训练的工作进程数。", global_batch_size:"单次更新中所有进程合计处理的样本数。"
};
function parameterNotes(key, item) {
  const notes = {...hints};
  if (item.group === "eneuro.nn.loss") Object.assign(notes, {
    x:"模型输出的原始分数或回归预测。", t:"与当前批次对应的目标张量。"
  });
  if (item.group === "eneuro.data") Object.assign(notes, {
    tensor:"单个输入张量，彩色图像使用 HWC 布局。", p:"本次调用执行变换的概率，范围为 0 到 1。"
  });
  if (item.group === "eneuro.base.functions") Object.assign(notes, {
    shape:"目标维度组成的元组。", axes:"重排后的轴编号顺序。", b:"可选的偏置向量，每个输出通道或特征一个值。",
    scale:"每个量化整数单位对应的浮点间隔。", zero_point:"表示浮点数 0 的整数值。"
  });
  if (item.group === "eneuro.profiling") Object.assign(notes, {
    output_dir:"报告保存目录。传 None 时在内存中保留结果。", sample_interval:"两次系统采样之间的秒数。",
    batch_every:"每隔多少批记录训练阶段，0 表示关闭批次计时。", cuda_timing:"是否使用 CUDA 事件记录设备耗时。",
    gpu:"是否采集 GPU 指标。", nvtx:"是否标记 NVTX 时间区间。", system_metrics:"是否启用后台系统资源采样。"
  });
  if (key.includes("DistributedConfig")) Object.assign(notes, {
    backend:"ps 表示参数服务器，ring 表示环形 Allreduce。", port:"参数服务器端口，0 表示自动分配。",
    metrics_dir:"各进程写入指标的目录，默认 metrics/ps。", timeout_s:"进程通信的超时秒数。"
  });
  if (key.includes("SearchSpace")) Object.assign(notes, {
    lr:"正数二元组 (下界, 上界)，在 log10 空间均匀采样。",
    optimizer:"可选优化器名称的非空序列。",batch_size:"可选批量大小组成的正整数序列。"
  });
  if (item.group === "eneuro.agent") Object.assign(notes, {
    executor:"用于评估候选配置的执行器。搜索入口也可直接传入目标函数。",
    trial_id:"当前试验的编号。", budget_s:"本次搜索的时间预算，单位为秒。",
    should_stop:"返回 True 时结束搜索的回调。", protocol:"记录数据划分与评估方式的协议。",
    deadline:"基于 perf_counter() 的绝对截止时刻。", max_samples:"限制参与实验的样本数。",
    inner_folds:"内层验证折数，1 采用单次留出。", split_seed:"数据划分使用的随机种子。"
  });
  if (key === "eneuro.base.Tensor") Object.assign(notes, {data:"列表、标量、NumPy 或 CuPy 数组。",name:"可选的张量名称。"});
  if (key.includes("BatchNorm")) notes.momentum = "更新运行统计量时保留旧值的比例。";
  if (key.includes("MomentumSGD")) notes.momentum = "更新时保留历史速度的比例。";
  if (key.includes("Trainer.fit")) notes.batch_size = "传给训练器的批量信息，实际批次由 DataLoader 划分。";
  if (key.includes("eneuro.agent.") && !key.includes("SearchSpace")) {
    delete notes.optimizer;
    delete notes.objective;
    if (key === "eneuro.agent.TrialResult") notes.objective = hints.objective;
  }
  const params = (item.params || []).filter(p => Object.hasOwn(notes, p));
  if (!params.length) return "";
  const title = params.length === item.params.length ? "参数说明" : "主要参数";
  return `<h2>${title}</h2><table>${params.map(p => `<tr><td><code>${p}</code></td><td>${notes[p]}</td></tr>`).join("")}</table>`;
}
const shapes = {
  "eneuro.nn.Linear":"(N, in_size) → (N, out_size)。权重 W 的形状为 (in_size, out_size)。",
  "eneuro.nn.Conv2d":"(N, Cᵢₙ, H, W) → (N, Cₒᵤₜ, H′, W′)。每个空间轴按 ⌊(输入长度 + 2 × pad − dilation × (核大小 − 1) − 1) / stride⌋ + 1 计算。",
  "eneuro.nn.Deconv2d":"(N, Cᵢₙ, H, W) → (N, Cₒᵤₜ, H′, W′)。每个空间轴的输出长度为 (输入长度 − 1) × stride − 2 × pad + dilation × (核大小 − 1) + 1。",
  "eneuro.nn.BatchNorm2d":"输入与输出均为 (N, C, H, W)，其中 C 等于 out_channels。",
  "eneuro.nn.MLP":"输入为 (N, D)，输出为 (N, fc_output_sizes[-1])。",
  "eneuro.nn.loss.crossEntropyError":"输入为 (N, C) 的类别分数，目标形状为 (N,) 或 (N, C)，返回标量损失。",
  "eneuro.nn.loss.softmaxCrossEntropy":"输入为 (N, C) 的类别分数以及 (N,) 的整数标签，返回标量损失。",
  "eneuro.nn.loss.sigmoidCrossEntropy":"输入与二值目标形状相同，例如 (N, 1) 或 (N, C)，返回标量损失。",
  "eneuro.nn.loss.meanSquaredError":"输入与回归目标通常同为 (N, D)。若预测形状为 (N, 1)，可用 (N,) 目标。返回标量损失。"
};
function apiPage(key) {
  const item = api[key], group = byId[item.group];
  const parent = key.slice(0, key.lastIndexOf("."));
  const aliases = Object.keys(data.aliases).filter(a => data.aliases[a] === key);
  const related = group.list.filter(k => k.startsWith(key + ".") || (api[parent] && k === parent));
  if (item.kind === "类" && group.id === "eneuro.nn" && key !== "eneuro.nn.Module") {
    related.push("eneuro.nn.Module", "eneuro.nn.Module.to", "eneuro.nn.Module.get_params_list");
  }
  if (["eneuro.nn.optim.SGD","eneuro.nn.optim.Adam","eneuro.nn.optim.MomentumSGD"].includes(key)) related.push("eneuro.nn.optim.Optimizer");
  let setupText = "";
  if (item.kind === "HTTP") setupText = `<h2>启动服务</h2><p>在项目根目录执行命令，再从另一个终端发起请求。</p>${codeBlock(data.start[key.split(".")[0]], "PowerShell")}`;
  else if (item.code.includes("import cupy") || key.endsWith(".compiler.module")) setupText = '<p class="banner">此示例使用 CuPy 和 CUDA 设备。<a href="#installation">查看环境配置</a></p>';
  return reading(`${crumbs('<a href="#api-reference">API 参考</a>', moduleLink(group.id,group.title))}
    <div class="kind">${item.kind === "HTTP" ? key.split(".")[0] : escapeHTML(group.id) + "　" + item.kind}</div>
    <h1>${escapeHTML(item.short)}</h1>
    ${item.kind === "HTTP" ? "" : `<div class="signature">${escapeHTML(item.signature)}</div>`}
    <p>${escapeHTML(item.usage)}</p>
    ${aliases.length ? `<p class="note">也可通过 <code>${escapeHTML(aliases.join("、"))}</code> 访问。</p>` : ""}
    ${parameterNotes(key,item)}${shapes[key] ? `<h2>输入与输出</h2><p>${shapes[key]}</p>` : ""}${setupText}
    <h2>使用示例</h2>${codeBlock(item.code)}
    ${related.length ? `<h2>相关接口</h2>${rows(related)}` : ""}
    <p class="footer">${moduleLink(item.group,"← " + group.title)}<a href="#training-example">完整训练示例 →</a></p>`);
}


const navLink = (id,label,symbol,count) => `<a href="#${id}">${icon(symbol)}${label}${count ? `<small>${count}</small>` : ""}</a>`;
const navGroups = (a,b) => groups.slice(a,b).map(([id,label,,symbol]) => navLink(id,label,symbol,byId[id].list.length)).join("");
$("#nav").innerHTML = `<h3>使用指南</h3>${guides.map(g => navLink(...g)).join("")}
  <h3>API 参考</h3>${navLink("api-reference","全部接口","layers",names.length)}${navGroups(0,9)}
  <h3>优化与性能</h3>${navGroups(9,-2)}<h3>服务与部署</h3>${navGroups(-2)}`;
$(".version").textContent = "v" + data.version;
const drawer = open => {
  document.body.classList.toggle("drawer", open);
  $("#menu").setAttribute("aria-expanded",String(open));
  $("#shade").hidden = !open;
};
$("#menu").onclick = () => drawer(!document.body.classList.contains("drawer"));
$("#shade").onclick = () => drawer(false);
$("#nav").addEventListener("click", () => drawer(false));

function updateTheme(dark) {
  document.documentElement.classList.toggle("dark",dark);
  $("#theme").setAttribute("aria-label",dark ? "切换浅色模式" : "切换深色模式");
  drawIcons();
  drawNetwork();
}
$("#theme").onclick = () => {
  const dark = !document.documentElement.classList.contains("dark");
  updateTheme(dark);
  try { localStorage.setItem("eneuro-dark", String(dark)); } catch {}
};
try { updateTheme(localStorage.getItem("eneuro-dark") === "true"); } catch {}

function render() {
  let hash;
  try { hash = decodeURIComponent(location.hash.slice(1)); } catch { hash = ""; }
  // HTTP routes contain slashes. Only the last segment can be a section anchor.
  const split = Object.hasOwn(api, hash) ? -1 : hash.lastIndexOf("/");
  const anchor = split < 0 ? "" : hash.slice(split + 1);
  const original = (split < 0 ? hash : hash.slice(0, split)) || "overview";
  const route = Object.hasOwn(legacy,original) ? legacy[original] :
    Object.hasOwn(data.aliases,original) ? data.aliases[original] : original;
  const current = Object.hasOwn(api,route) ? api[route].group : route;
  const tab = current === "training-example" ? current : guides.some(g => g[0] === current) ? "overview" : "api-reference";
  $("header nav a.active")?.classList.remove("active");
  $(`header nav a[href="#${tab}"]`).classList.add("active");
  for (const link of document.querySelectorAll("#nav a")) {
    const active = link.hash === "#" + current;
    link.classList.toggle("active",active);
    if (active) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  }
  const active = $("#nav a.active");
  if (active && (active.offsetTop < $("#nav").scrollTop || active.getBoundingClientRect().bottom > innerHeight)) {
    $("#nav").scrollTop = active.offsetTop - 80;
  }
  const pages = {
    overview:home, quickstart:home, installation:install, faq, "api-reference":reference,
    "training-example":() => {
      if (anchor === "direct" || anchor === "agent") trainingMode = anchor;
      return tutorial(trainingMode);
    }
  };
  let html;
  if (Object.hasOwn(pages,route)) html = pages[route]();
  else if (Object.hasOwn(byId,route)) html = modulePage(byId[route]);
  else if (Object.hasOwn(api,route)) html = apiPage(route);
  else html = '<div><h1>未找到该条目</h1><p><a href="#api-reference">浏览全部 API</a></p></div>';
  $("#main").innerHTML = html;
  const headings = [...document.querySelectorAll("article h2")];
  if ($(".side-index")) {
    $(".side-index").innerHTML = headings.length > 1 ? "<strong>本页目录</strong>" + headings.map((heading,i) => {
      heading.id ||= "part-" + i;
      return moduleLink(route + "/" + heading.id,heading.textContent);
    }).join("") : "";
    $(".side-index").hidden = headings.length < 2;
  }
  document.title = $("h1").textContent + (route === "overview" ? "" : " · EnNeuro 文档");
  drawIcons();
  drawNetwork();
  const target = route === "quickstart" ? "quickstart" : route === "training-example" && ["agent","direct"].includes(anchor) ? "config" : anchor;
  const section = target && document.getElementById(target);
  if (section) section.scrollIntoView();
  else window.scrollTo(0,0);
}
window.addEventListener("hashchange",render);
window.addEventListener("resize",drawNetwork);
document.addEventListener("click", async event => {
  const link = event.target.closest("a");
  if (link?.classList.contains("skip")) {
    event.preventDefault();
    $("#main").focus();
    return;
  }
  if (link?.hash === location.hash && location.hash) render();
  const button = event.target.closest("button");
  if (!button) return;
  if (button.hasAttribute("data-tab")) {
    $("#quick").innerHTML = quick(Number(button.dataset.tab));
    $("#quick button.active").focus({preventScroll:true});
  }
  if (button.dataset.mode) {
    trainingMode = button.dataset.mode;
    $("#mode").innerHTML = modePanel(trainingMode);
    $("#mode button.active").focus({preventScroll:true});
    history.replaceState(null,"","#training-example/" + button.dataset.mode);
  }
  if (button.hasAttribute("data-download")) {
    const blob = new Blob([data.script], {type:"text/x-python;charset=utf-8"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "train_example.py";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }
  if (button.classList.contains("copy")) {
    const clone = button.closest(".block").querySelector("code").cloneNode(true);
    clone.querySelectorAll(".ln").forEach(node => node.remove());
    let copied = false;
    try {
      await navigator.clipboard.writeText(clone.textContent);
      copied = true;
    } catch {
      const field = document.createElement("textarea");
      field.value = clone.textContent;
      field.style.cssText = "position:fixed;opacity:0;top:0";
      document.body.append(field);
      field.select();
      copied = document.execCommand("copy");
      field.remove();
    }
    button.textContent = copied ? "已复制" : "请手动复制";
    setTimeout(() => { button.innerHTML = '<i class="copy-icon"></i><span>复制</span>'; }, 1600);
  }
});
const dialog = $("#search"), query = $("#query"), matches = $("#matches");
const searchItems = [
  ...guides.map(([key,label]) => [key,label,"使用指南"]),
  ["training-example/agent","Agent 搜索配置","完整训练示例 · 用验证集损失选择学习率、批量大小和优化器"],
  ["training-example/direct","直接配置","完整训练示例 · 指定学习率、批量大小和优化器"],
  ...groups.map(([key,label,desc]) => [key,label,key + " · " + desc]),
  ...names.map(key => [key,key,api[key].usage]),
  ...Object.entries(data.aliases).map(([alias,key]) => [key,alias,"同一接口 · " + key])
];
let selected = 0;
function selectMatch(index) {
  const items = matches.children;
  matches.querySelector(".current")?.classList.remove("current");
  if (items[0]?.tagName !== "A") return;
  selected = (index + items.length) % items.length;
  items[selected].classList.add("current");
  items[selected].scrollIntoView({block:"nearest"});
}
function filter() {
  const q = query.value.trim().toLowerCase();
  const tokens = q.split(/\s+/);
  const hits = q ? searchItems.filter(([,label,desc]) =>
    tokens.every(token => (label + " " + desc).toLowerCase().includes(token))
  ).map(entry => {
    const label = entry[1].toLowerCase();
    const exact = label === q || label.endsWith("." + q);
    const alias = entry[0] !== entry[1] && Object.hasOwn(api,entry[0]);
    const score = (exact ? 0 : label.includes(q) ? 1 : 2) + (alias && label !== q ? 3 : 0);
    return {entry,score};
  }).sort((a,b) => a.score-b.score || a.entry[1].length-b.entry[1].length).map(hit => hit.entry) :
    searchItems.slice(0,12);
  $("#total").textContent = q ? `${hits.length} 条结果` : "常用入口";
  matches.innerHTML = hits.map(([id,label,desc]) => `<a href="#${encodeURIComponent(id)}">${escapeHTML(label)}<small>${escapeHTML(desc)}</small></a>`).join("") || "<p>没有匹配项，试试其他关键词。</p>";
  selectMatch(0);
}
function openSearch() {
  drawer(false);
  dialog.showModal();
  query.value = "";
  query.focus();
  filter();
}
$("#open-search").onclick = openSearch;
$("#cancel").onclick = () => dialog.close();
query.oninput = filter;
dialog.addEventListener("click", event => {
  if (event.target === dialog || event.target.closest("a")) dialog.close();
});
document.addEventListener("keydown", event => {
  if (event.isComposing) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (dialog.open) dialog.close(); else openSearch();
  }
  if (event.key === "Escape") drawer(false);
  if (!dialog.open || event.target !== query) return;
  if (["ArrowDown","ArrowUp"].includes(event.key)) {
    event.preventDefault();
    selectMatch(selected + (event.key === "ArrowDown" ? 1 : -1));
  }
  if (event.key === "Enter") matches.querySelector(".current")?.click();
});
render();
