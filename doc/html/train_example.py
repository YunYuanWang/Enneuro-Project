"""用 EnNeuro 在 CPU 上训练三分类模型。运行时选择 --mode direct 或 --mode agent。"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from eneuro import nn
from eneuro.agent import AutoMLAgent, SearchSpace, TrialResult
from eneuro.base import Config, Tensor, relu
from eneuro.utils.model_state import load_model_state_dict, model_state_dict


def make_data():
    """从三个二维高斯分布采样，固定训练、验证、测试集。"""
    rng = np.random.default_rng(42)
    centers = np.array([[-1.5, -1], [1.5, -1], [0, 1.5]])
    y = rng.permutation(np.repeat(np.arange(3), 160))
    x = rng.normal(centers[y], 0.8).astype(np.float32)
    return (x[:320], y[:320]), (x[320:400], y[320:400]), (x[400:], y[400:])


def build_model():
    return nn.Sequential(
        nn.Linear(16, in_size=2, weight_init="kaiming_normal"),
        relu,
        nn.Linear(3, in_size=16),
    )


def train(config, data, epochs):
    # 每轮试验使用相同的初始权重和样本顺序，重新创建优化器。
    np.random.seed(7)
    rng = np.random.default_rng(7)
    model = build_model()
    optimizer_cls = {"adam": nn.optim.Adam, "sgd": nn.optim.SGD}[config["optimizer"]]
    optimizer = optimizer_cls(model.get_params_list(), lr=config["lr"])
    x, y = data
    size = config["batch_size"]
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), size):
            batch = order[start:start + size]
            optimizer.zero_grad()
            logits = model(Tensor(x[batch]))
            loss = nn.loss.crossEntropyError(logits, Tensor(y[batch]))
            loss.backward()
            optimizer.step()
    return model


def evaluate(model, data):
    x, y = data
    with Config.test_mode(), Config.no_grad():
        logits = model(Tensor(x))
        loss = nn.loss.crossEntropyError(logits, Tensor(y))
        accuracy = np.mean(logits.data.argmax(axis=1) == y)
    return float(loss.data), float(accuracy)


def search(train_data, val_data, epochs, trials):
    def objective(config):
        candidate = train(config, train_data, epochs)
        loss, accuracy = evaluate(candidate, val_data)
        print(f"val_loss={loss:.4f}  val_acc={accuracy:.2%}  {config}")
        return TrialResult(objective=loss, metrics={"val_acc": accuracy})

    space = SearchSpace(lr=(0.001, 0.05), batch_size=(16, 32), optimizer=("sgd", "adam"))
    result = AutoMLAgent(objective, space, n_trials=trials, seed=7).run()
    if result.best_config is None:
        raise RuntimeError(result.trials[0]["result"]["error"])
    return result.best_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["direct", "agent"], default="direct")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "doc_example")
    args = parser.parse_args()
    if args.epochs < 1 or args.trials < 1:
        parser.error("--epochs 和 --trials 必须为正整数")

    train_data, val_data, test_data = make_data()
    if args.mode == "direct":
        config = {"lr": 0.01, "batch_size": 32, "optimizer": "adam"}
    else:
        config = search(train_data, val_data, args.epochs, args.trials)

    # 用选定配置从头训练，保存权重并在新模型上加载，最后评估独立测试集。
    model = train(config, train_data, args.epochs)
    val_loss, val_acc = evaluate(model, val_data)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.mode}.npz"
    np.savez(path, **model_state_dict(model))
    restored = build_model()
    with np.load(path, allow_pickle=False) as weights:
        load_model_state_dict(restored, weights)
    test_loss, test_acc = evaluate(restored, test_data)
    print(f"mode={args.mode}  config={config}")
    print(f"val_loss={val_loss:.4f}  val_acc={val_acc:.2%}")
    print(f"test_loss={test_loss:.4f}  test_acc={test_acc:.2%}")
    print(f"weights={path}")


if __name__ == "__main__":
    main()
