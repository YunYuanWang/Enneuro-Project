"""Web 管理服务与 Serving 推理服务的 HTTP 用法，供离线文档构建器读取。"""

from textwrap import dedent


START = {
    "web_server": r"python -m uvicorn web_server.main:app --app-dir .\code --host 127.0.0.1 --port 8000",
    "serving": r"""$env:PYTHONPATH = (Resolve-Path .\code).Path
python -c "from serving import ServingServer; ServingServer(host='127.0.0.1', port=8080).run()" """.strip(),
}

ENTRIES = {}


def _add(route, description, *, setup="", options="", show="print(response.json())", stream=False):
    """用路由本身生成独立示例，保证示例中的方法、地址和标题一致。"""
    service, request = route.split(".", 1)
    method, path = request.split(" ", 1)
    port = {"web_server": 8000, "serving": 8080}[service]
    lines = ["import requests"]
    if setup:
        lines.append(dedent(setup).strip())
    prefix = "f" if "{" in path else ""
    lines.append(f'url = {prefix}"http://127.0.0.1:{port}{path}"')
    if stream:
        lines.extend([
            "with requests.get(url, stream=True, timeout=(5, 120)) as response:",
            "    response.raise_for_status()",
            "    for line in response.iter_lines(decode_unicode=True):",
            "        if line:",
            "            print(line)",
        ])
    else:
        arguments = f", {options}" if options else ""
        lines.extend([
            f"response = requests.{method.lower()}(url{arguments}, timeout=30)",
            "response.raise_for_status()",
            show,
        ])
    ENTRIES[route] = (description, "\n".join(lines))


_add("web_server.GET /", "读取服务入口说明。浏览器可访问 /docs 查看交互式接口，已挂载前端时可访问 /app。")
_add("web_server.GET /ping", "确认 Web 服务可达。成功响应的 status 为 ok。")
_add("web_server.GET /api/system/stats",
     "查询主机的 CPU 使用率、内存用量和 GPU 0 的采样结果。采集器缺少可用 GPU 数据时，gpu 为 null。")

_add("web_server.GET /api/models/presets", "列出模型预设及其构造参数和建议输入。将 name 传给构建接口的 preset。")
_add("web_server.GET /api/models", "列出当前服务进程中已注册模型的 model_id 和 type。")
_add("web_server.POST /api/models/build",
     "用 preset 构建模型，也可传入由 type 和 params 组成的 layers 列表。weight_init 可选。返回 model_id 和 model_type。",
     setup='body = {"preset": "LeNet", "weight_init": "kaiming_normal"}',
     options="json=body", show='print(response.json()["model_id"])')

_MODEL = 'model_id = input("输入构建或加载接口返回的 model_id ").strip()'
_add("web_server.GET /api/models/{model_id}", "按已注册的 model_id 查询模型类型。ID 已失效时返回 404。", setup=_MODEL)
_add("web_server.GET /api/models/{model_id}/architecture",
     "读取现有模型的子层树。每层的 attr 是属性名，full 是完整路径，children 是嵌套子层。",
     setup=_MODEL, show='print(response.json()["layers"])')
_add("web_server.POST /api/models/{model_id}/save",
     "将指定模型的配置和当前参数写入服务器 saved_models 目录，返回文件名与路径。省略 name 时按模型 ID 命名，同名文件会覆盖。",
     setup=_MODEL, options='json={"name": "lenet_demo"}')
_add("web_server.GET /api/models/saved/list",
     "列出 saved_models 下的 JSON 权重文件。has_config 表示包含内嵌配置或存在配套配置文件。")
_add("web_server.POST /api/models/saved/load",
     "传入保存接口返回的 file 以载入权重。示例要求 lenet_demo.json 已保存且有模型配置。缺少配置时，在请求体中补充同结构模型的 target_model_id。",
     options='json={"file": "lenet_demo.json"}')
_add("web_server.POST /api/models/saved/import-config",
     "读取含 model_config 的权重文件或配套 .config.json，创建参数重新初始化的新实例。示例使用此前保存的 lenet_demo.json。",
     options='json={"file": "lenet_demo.json"}')
_add("web_server.DELETE /api/models/{model_id}",
     "从运行中的模型注册表移除指定模型及其配置。输入准备移除的 model_id。磁盘权重可通过 saved/load 再次载入。", setup=_MODEL)

_add("web_server.POST /api/datasets/register",
     "注册服务器本地已有的图片分类目录或包含 MNIST 风格 .pkl 的目录。图片按类别分子目录。示例将图像缩放到 32×32，返回 dataset_id。",
     setup="""
        path = input("输入服务端数据集目录的绝对路径 ").strip()
        body = {"name": "digits", "path": path, "resize_w": 32, "resize_h": 32}
     """, options="json=body")
_add("web_server.POST /api/datasets/upload",
     "以 multipart 表单的 file 字段上传 ZIP。将各类别文件夹放在压缩包根目录。服务端解压后自动注册并返回 dataset_id。",
     setup="""
        from pathlib import Path
        archive = Path(input("输入本机 ZIP 文件的完整路径 ").strip())
        files = {"file": (archive.name, archive.read_bytes(), "application/zip")}
     """, options="files=files")
_add("web_server.GET /api/datasets", "列出当前进程已注册的数据集。使用 dataset_id 预览数据或发起训练。")
_add("web_server.GET /api/datasets/{dataset_id}/preview",
     "按已注册的 dataset_id 读取前 n 个样本，默认 9 个。响应包含总数、类别及每个样本的标签和 Base64 PNG 缩略图。",
     setup='dataset_id = input("输入注册或上传接口返回的 dataset_id ").strip()',
     options='params={"n": 4}', show='print(response.json()["total"], response.json()["classes"])')

_add("web_server.POST /api/training/start",
     "提供模型和数据集 ID，在后台按模型配置重新实例化网络并训练。示例使用 LeNet 和 32×32 灰度分类数据。可选优化器有 adam、sgd 和 momentum_sgd。记录返回的 task_id 以查询进度。",
     setup="""
        body = {
            "model_id": input("输入 LeNet 的 model_id ").strip(),
            "dataset_id": input("输入灰度数据集的 dataset_id ").strip(),
            "epochs": 3, "batch_size": 32, "lr": 0.001,
            "optimizer": "adam", "device": "cpu", "val_split": 0.2,
        }
     """, options="json=body", show='print(response.json()["task_id"])')
_TASK = 'task_id = input("输入训练启动接口返回的 task_id ").strip()'
_add("web_server.GET /api/training/{task_id}/status",
     "查询任务状态和已完成的轮数 num_epochs_done。任务 ID 由训练启动接口返回。", setup=_TASK)
_add("web_server.GET /api/training/{task_id}/stream",
     "通过服务器发送事件（SSE）读取训练队列。启动任务后连接一次，按行处理 event 和 data。收到 done 或 error 后服务端结束响应。多个订阅者共享同一个消费队列。",
     setup=_TASK, stream=True)
_add("web_server.POST /api/training/{task_id}/stop",
     "对正在运行的任务请求停止。返回 ok 后可通过状态接口查看进度。", setup=_TASK)

_IMAGE = """
    import base64
    from pathlib import Path
    image = Path(input("输入 PNG 或 JPEG 文件的完整路径 ").strip())
    body = {
        "model_id": input("输入 LeNet 的 model_id ").strip(),
        "target_layer_name": "conv2",
        "image_base64": base64.b64encode(image.read_bytes()).decode("ascii"),
    }
"""
_add("web_server.POST /api/explain/gradcam",
     "选择已注册 LeNet 的 conv2 层，传入图像文件内容的 Base64 字符串。class_idx 可指定目标类别，省略时解释预测类别。响应中的 heatmap 和 overlay 是 Base64 PNG。",
     setup=_IMAGE, options="json=body", show='print(response.json().keys())')
_add("web_server.POST /api/explain/feature_maps",
     "选择现有模型的目标层并提交 Base64 图像。示例读取 LeNet 的 conv2 输出。maps 按通道返回编号和归一化后的 Base64 PNG。",
     setup=_IMAGE, options="json=body", show='print(response.json()["num_channels"])')

_add("web_server.POST /api/monitor/push",
     "从外部训练脚本推送一条指标。相同 run_id 的事件归为同一运行，服务在内存中保留最近 5000 条记录。",
     setup="""
        event = {
            "run_id": "demo-01", "run_name": "LeNet",
            "type": "epoch", "epoch": 1, "train_loss": 0.42, "train_acc": 0.86,
        }
     """, options="json=event")
_add("web_server.GET /api/monitor/runs",
     "列出所有监控运行的 ID、名称、首末时间戳和历史事件数量。")
_add("web_server.GET /api/monitor/stream/{run_id}",
     "先用 push 上报一条 demo-01 指标，再订阅 SSE。服务先回放历史，再推送新事件。空闲时约每 25 秒发送心跳。按 Ctrl+C 结束订阅。",
     setup='run_id = "demo-01"', stream=True)
_add("web_server.DELETE /api/monitor/runs/{run_id}",
     "清除指定运行在监控面板中的记录和历史事件。若同一 run_id 再次上报，服务会创建新记录。",
     setup='run_id = input("输入准备清除的 run_id ").strip()')

_add("serving.GET /ping", "检查推理进程是否可达。正常响应包含 status 为 success、message 为 pong。")
_add("serving.GET /health",
     "读取状态、模型版本和运行秒数。服务尝试加载 MODEL_PATH 下的 model_light.json，默认目录为 ./models。加载成功时版本为 1.0，回退到内置演示模型时版本为 1.0.0，两者都可能显示 healthy。")
_add("serving.POST /predict",
     "提交二维数组 inputs，每行一个样本。AutoDriveNet 的输入按通道、高、宽展开为 3×120×160 个值。示例以全零输入检查调用。响应包含扁平 predictions、model_version 和 latency_ms。内置演示模型也支持三元素向量。",
     setup='body = {"inputs": [[0.0] * (3 * 120 * 160)]}', options="json=body")
