"""本地预测器、HTTP 服务器及客户端的公开 Python 接口。"""

_PREDICTOR = """from serving import Predictor

predictor = Predictor(model_path="./models")
"""

_SERVER = """from serving import ServingServer

server = ServingServer(host="127.0.0.1", port=8080)
"""

_CLIENT = """from serving import ServingClient

client = ServingClient(host="127.0.0.1", port=8080)
"""


ENTRIES = {
    "serving.Predictor": (
        "在当前进程创建预测器。model_path 指向包含 model_light.json 的目录，默认取环境变量 MODEL_PATH 或 ./models。"
        "构造时自动加载 AutoDriveNet。文件缺失或加载失败时会记录日志并使用内置演示模型。",
        _PREDICTOR + "print(predictor.model_path, predictor.get_model_version())",
    ),
    "serving.Predictor.load_model": (
        "权重更新后调用此方法，从当前 model_path 重新加载 model_light.json，原地替换预测模型。"
        "加载失败会回退到演示模型，可检查日志和实际模型类型。",
        _PREDICTOR + "predictor.load_model()\nprint(type(predictor.model).__name__)",
    ),
    "serving.Predictor.is_ready": (
        "检查预测器当前是否持有模型，返回布尔值。演示模型也会返回 True，示例同时查看模型类型。",
        _PREDICTOR + "print(predictor.is_ready(), type(predictor.model).__name__)",
    ),
    "serving.Predictor.get_model_version": (
        "读取版本字符串。新建实例成功加载 AutoDriveNet 时返回 1.0，初次加载回退到演示模型时为 1.0.0。",
        _PREDICTOR + "print(predictor.get_model_version())",
    ),
    "serving.Predictor.predict": (
        "本地批量预测，返回展平的浮点数列表。AutoDriveNet 要求每行按通道、高、宽依次展开 3×120×160 个数。"
        "示例用全零输入检查形状，实际使用时按训练时的预处理传入图像。空批次返回空列表。",
        _PREDICTOR + "sample = [0.0] * (3 * 120 * 160)\nprint(predictor.predict([sample]))",
    ),
    "serving.ServingServer": (
        "构造 FastAPI 应用和本地预测器。缺省地址和端口由 SERVING_HOST、SERVING_PORT 控制，默认 localhost 和 8080。"
        "通过 app 可在启动前查看路由。",
        _SERVER + 'print(list(server.app.openapi()["paths"]))',
    ),
    "serving.ServingServer.run": (
        "在当前进程启动 Uvicorn，阻塞至服务退出。在另一个终端运行客户端示例，按 Ctrl+C 停止服务。",
        _SERVER + "server.run()",
    ),
    "serving.ServingClient": (
        "构造 HTTP 客户端，host 填主机名或 IP，port 填推理服务端口。实例的 base_url 可用于核对地址。",
        _CLIENT + "print(client.base_url)",
    ),
    "serving.ServingClient.ping": (
        "先启动推理服务，再检查 HTTP 连通性。请求超时设为 5 秒。成功返回包含 success 和 pong 的字典，"
        "网络或 HTTP 错误时返回 status 为 error 的字典。",
        _CLIENT + 'reply = client.ping()\nprint(reply["status"], reply["message"])',
    ),
    "serving.ServingClient.health": (
        "查询运行中服务的就绪状态、模型版本和运行秒数。演示模型也可能显示 healthy。请求失败时从 message 读取原因。",
        _CLIENT + 'reply = client.health()\nprint(reply.get("message", reply))',
    ),
    "serving.ServingClient.predict": (
        "向运行中的服务提交二维样本列表，超时设为 30 秒。成功返回 predictions、model_version 和 latency_ms。"
        "可选 version 随请求发送，当前服务使用已加载的模型进行预测。",
        _CLIENT + """sample = [0.0] * (3 * 120 * 160)
reply = client.predict([sample])
if reply.get("status") == "error":
    raise RuntimeError(reply["message"])
print(reply["predictions"], reply["model_version"], reply["latency_ms"])""",
    ),
}
