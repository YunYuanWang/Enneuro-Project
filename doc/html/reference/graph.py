"""Low-level computation graphs, pattern matching and operation recording."""

ENTRIES = {}


def add(name, description, example):
    ENTRIES["eneuro.ao." + name] = description, example.strip()


# A graph assembled by hand keeps the original tensors alive.
node = """import weakref
from eneuro.ao.graph import Node, NodeType
from eneuro.base import Tensor

x = Tensor([-1., 2.])
node = Node(weakref.ref(x), node_id=0, node_type=NodeType.TENSOR)
"""
add("graph.get_obj", "取得节点保存的原始对象。对于弱引用返回它指向的对象，引用失效时返回 None。普通对象会直接返回。",
    """import weakref
from eneuro.ao.graph import get_obj
from eneuro.base import Tensor

x = Tensor([-1., 2.])
print(get_obj(weakref.ref(x)) is x)  # True""")
add("graph.Node", "用对象或弱引用、唯一编号和节点类别创建独立节点。向计算图添加对象时通常由 Graph.add_node 自动分配编号。",
    node + "print(node.id, node.type, node.name)")
add("graph.Node.true_obj", "读取节点背后的张量或算子。弱引用方式保存张量时，需让源张量在读取时仍然存活。",
    node + "print(node.true_obj.data)")

graph = """from eneuro.ao.graph import Graph, NodeType
from eneuro.base import Tensor, functions as F

graph = Graph()
x = Tensor([-1., 2.])
source = graph.add_node(x)
op = graph.add_node(F.ReLU())
"""
connected = graph + """target = graph.add_node(op.true_obj(x))
graph.add_edge(source, op)
graph.add_edge(op, target)
"""
for key, text, prefix, call in [
    ("NodeType", "枚举图中两类节点。用 node.type 判断节点是张量还是算子。", graph,
     "print(source.type == NodeType.TENSOR, op.type == NodeType.FUNCTION)"),
    ("NodeType.TENSOR", "张量节点标记，既可表示数据与参数，也可表示算子中间结果。", graph,
     "print([n.id for n in graph.nodes.values() if n.type == NodeType.TENSOR])"),
    ("NodeType.FUNCTION", "算子节点标记，用于在遍历中筛选计算步骤。", graph,
     "print([n.name for n in graph.nodes.values() if n.type == NodeType.FUNCTION])"),
    ("Graph", "创建由张量节点和算子节点交替连接的有向图。下面手动连接输入、ReLU 算子和输出。", connected,
     "print(len(graph.tensor_nodes), len(graph.func_nodes))  # 2 1"),
    ("Graph.add_node", "注册 Tensor 或 Function 并返回 Node。重复注册同一对象会复用原节点。", graph,
     "print(graph.add_node(x) is source)  # True"),
    ("Graph.add_edge", "按数据流方向连接两个类型不同的节点，重复添加同一条边时保留一份记录。", graph,
     "graph.add_edge(source, op)\nprint(graph.output_edges[source.id])"),
    ("Graph.get_predecessors", "列出所有直接前驱节点。对算子调用时可读取其输入张量节点。", connected,
     "print([n.id for n in graph.get_predecessors(op)])  # [0]"),
    ("Graph.get_successors", "列出所有直接后继节点。对张量调用时可检查有哪些算子消费它。", connected,
     "print([n.name for n in graph.get_successors(source)])  # ['ReLU']"),
    ("Graph.topological_order", "按数据依赖关系返回节点列表，保证每个前驱早于其后继。检测到环时抛出 ValueError。", connected,
     "print([n.id for n in graph.topological_order()])  # [0, 1, 2]"),
    ("Graph.clone", "复制节点和边，便于独立调整拓扑。原图和副本共享底层张量、算子及已记录的参数字典。", connected,
     "copy = graph.clone()\nprint(copy.nodes[0].true_obj is x)  # True"),
    ("Graph.visualize", "将节点、名称和有向边写入 Graphviz DOT 文本文件。示例使用临时目录并打印文件内容。", connected,
     """from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "relu.dot"
    graph.visualize(str(path))
    print(path.read_text(encoding="utf-8"))"""),
]:
    add("graph." + key, text, prefix + call)

# Match against a recorded convolution with known input and output shapes.
conv = """import numpy as np
from eneuro import ao, nn
from eneuro.ao import pattern
from eneuro.base import Tensor, functions as F

x = Tensor(np.ones((1, 1, 6, 6), dtype=np.float32))
model = nn.Sequential(nn.Conv2d(2, 3, in_channels=1), F.relu)
with ao.trace_context() as tracer:
    y = model(x)
graph = tracer.get_graph()
"""
matcher = conv + "matcher = pattern.PatternMatcher(graph, ao.FusionRegistry)\n"
match = matcher + "match = matcher.find_all_matches()[0]\n"
add("graph.Graph.replace_subgraph", "将内部算子及中间张量替换为一个新算子，边界的输入、输出张量保留在图中。返回新节点，传入的图会被原地修改。",
    match + """fused = match.create_fused_func(graph)
node = graph.replace_subgraph(
    match.get_subgraph_nodes(graph), match.input_tensors, match.output_tensors, fused
)
print(node.name)  # FusedConvReLU""")

strategy = """from eneuro.ao import NodeMatcher
from eneuro.ao.graph import Graph
from eneuro.ao.pattern import MatchStrategy
from eneuro.base import functions as F
from eneuro.base.core import Function

node = Graph().add_node(F.ReLU())
"""
for key, text, kind, result in [
    ("MatchStrategy", "选择 NodeMatcher 的类型匹配方式。默认 EXACT 只匹配同一类型，SUBTYPE 还能匹配该类型的子类。", "SUBTYPE", True),
    ("MatchStrategy.EXACT", "要求节点保存的算子与给定类完全相同。示例以基类 Function 检查 ReLU。", "EXACT", False),
    ("MatchStrategy.SUBTYPE", "使用 isinstance 检查类型。传入算子基类可一次匹配多个子类。", "SUBTYPE", True),
]:
    add("pattern." + key, text, strategy + f"""matcher = NodeMatcher(Function, strategy=MatchStrategy.{kind})
print(matcher.matches(node))  # {result}""")

for key, text, prefix in [
    ("create_conv_relu_pattern", "构造卷积接 ReLU 的融合模式。从候选卷积节点启动匹配，检查两个算子是否可以连接为同一条链。", conv),
    ("create_conv_bn_relu_pattern", "构造卷积、二维批归一化再接 ReLU 的融合模式。批归一化层的通道数应等于卷积输出通道数。",
     conv.replace("in_channels=1), F.relu", "in_channels=1), nn.BatchNorm2d(2), F.relu")),
]:
    add("pattern." + key, text, prefix + f"""rule = pattern.{key}()
start = next(n for n in graph.func_nodes.values() if isinstance(n.true_obj, F.Conv2d))
result = rule.match_start(graph, start)
print(result.pattern.name)""")

for key, text, prefix, call in [
    ("PatternMatcher", "将图和模式注册表交给匹配器，使用 find_all_matches() 收集可融合区域。", matcher,
     "print(len(matcher.find_all_matches()))  # 1"),
    ("PatternMatcher.find_all_matches", "按拓扑次序搜索已注册模式，重叠时优先保留算子数量较多的匹配。返回互不重叠的 MatchResult 列表。", matcher,
     "for result in matcher.find_all_matches():\n    print(result.pattern.name)"),
    ("MatchResult", "一次成功匹配的结果，记录模式、按顺序匹配的算子和子图边界张量。可先检查候选算子，再决定是否融合。", match,
     "print(isinstance(match, pattern.MatchResult))\nprint([n.name for n in match.matched_nodes])"),
    ("MatchResult.get_subgraph_nodes", "获取参与替换的算子与中间张量节点，边界张量另见 input_tensors 和 output_tensors。返回顺序无保证。", match,
     "nodes = match.get_subgraph_nodes(graph)\nprint(sorted(n.id for n in nodes))"),
    ("MatchResult.replace", "根据匹配结果在原图中创建融合算子并重新连接边界，返回新节点。替换后重新创建执行器。", match,
     "node = match.replace(graph)\nresult = ao.GraphExecutor(graph).forward(x)\nprint(node.name, result.shape)"),
    ("MatchResult.create_fused_func", "读取已匹配的步幅、填充等属性并构造融合算子。卷积与批归一化融合时此方法也会调整参数连边，完整替换可直接调用 replace。", match,
     "fused = match.create_fused_func(graph)\nprint(type(fused).__name__)  # FusedConvReLU"),
]:
    add("pattern." + key, text, prefix + call)

record = """import weakref
from eneuro.ao.tracer import Tracer
from eneuro.base import Tensor, functions as F

tracer = Tracer()
x = Tensor([-1., 2.])
op = F.ReLU()
y = op(x)
tracer.record(op, [weakref.ref(x)], [weakref.ref(y)])
"""
for key, text, call in [
    ("Tracer", "创建独立记录器。手动记录时传入具体算子与张量弱引用，自动记录可通过 ao.trace_context() 进入跟踪环境。",
     "print(len(tracer.get_graph().nodes))  # 3"),
    ("Tracer.record", "记录一次已经执行的 Function 调用，分别给出输入、输出张量的弱引用列表。保留张量以便后续解析节点。",
     "print([n.name for n in tracer.get_graph().topological_order()])"),
    ("Tracer.get_graph", "取出当前记录器正在构建的 Graph 对象。若要独立调整边，可在原始张量存活时调用 clone。",
     "graph = tracer.get_graph()\nprint(len(graph.func_nodes))  # 1"),
    ("Tracer.clear", "切换到空图并清空算子参数缓存。调用前已取出的图仍可通过原变量访问。",
     "previous = tracer.get_graph()\ntracer.clear()\nprint(len(previous.nodes), len(tracer.get_graph().nodes))  # 3 0"),
]:
    add("tracer." + key, text, record + call)
