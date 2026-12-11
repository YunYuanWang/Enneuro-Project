"""Check alignment and export per-epoch data, loss and time figures."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

COLORS = ["#1055A0", "#D4512B", "#8B51B3", "#008674"]
INK = "#142D45"
MUTED = "#4C647A"


def validate(folder, names):
    cfg = json.loads((folder/"config.json").read_text())
    results = [json.loads((folder/(n+".json")).read_text()) for n in names]
    for name, run in zip(names, results):
        if (run["name"] != name or run["run"] != cfg["run"] or
                run["parameters"] != 11180033 or len(run["rows"]) != cfg["epochs"]):
            raise ValueError("Mismatched results for "+name)
        for i, row in enumerate(run["rows"], 1):
            if (row["epoch"] != i or len(row["batches"])*cfg["batch"] != cfg["samples"]
                    or not np.isfinite(row["seconds"]) or row["seconds"] <= 0
                    or not np.isfinite(row["mse"]) or row["mse"] <= 0
                    or not np.isclose(np.mean(row["batches"]), row["mse"], rtol=1e-10, atol=0)):
                raise ValueError("Invalid training record for "+name)
    if results[0]["audit"]["backend"] != "rawmodule" or not results[0]["audit"]["kernels"]:
        raise ValueError("No EnNeuro CUDA C kernels reported")
    if results[names.index("TensorFlow")]["audit"].get("convolution") != "gather+matmul":
        raise ValueError("Unexpected TensorFlow convolution implementation")
    first = [run["rows"][0]["batches"][0] for run in results]
    np.testing.assert_allclose(first, first[0], rtol=1e-4, atol=1e-7)
    if cfg["epochs"]*cfg["samples"]//cfg["batch"] >= 2:
        second = [sum([r["batches"] for r in run["rows"][:2]], [])[1] for run in results]
        np.testing.assert_allclose(second, second[0], rtol=1e-4, atol=1e-7)
    return cfg, results


def polish(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE3EA", linewidth=.8)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#B9C8D4")
    ax.tick_params(length=0, pad=7, colors=MUTED)


def report(folder, names, archives=()):
    cfg, results = validate(folder, names)
    trials = []
    ids = {cfg["run"]}
    for archive in archives:
        meta, runs = validate(archive, names)
        if (meta["run"] in ids or any(meta[k] != cfg[k] for k in
                ("sha256","commit","gpu","lr","elementwise_limit","dataset","batch","epochs"))):
            raise ValueError("Different workloads or duplicate run")
        ids.add(meta["run"])
        trials.append(runs)
    trials.append(results)
    if archives:
        folder = folder/"combined"
        folder.mkdir(exist_ok=True)
    def stack(k):
        return np.array([[[r[k] for r in run["rows"]] for run in group] for group in trials])
    def matrix(k):
        return np.median(stack(k),axis=0)
    loss, seconds = matrix("mse"), matrix("seconds")
    delta = 100*(loss[0]-loss)/loss
    timings = stack("seconds").sum(axis=2)
    total = np.median(timings,axis=0)
    lo, hi = timings.min(axis=0), timings.max(axis=0)
    if archives:
        with (folder/"repeats.csv").open("w",newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["run","framework","final_mse","total_s"])
            for group, times in zip(trials,timings):
                for run, t in zip(group,times):
                    w.writerow([run["run"],run["name"],run["rows"][-1]["mse"],t])
    epochs = np.arange(1,cfg["epochs"]+1)
    with (folder/"epochs.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["epoch","framework","train_mse","enneuro_minus_reference_pct","seconds"])
        for j, ep in enumerate(epochs):
            for i, name in enumerate(names):
                w.writerow([ep,name,loss[i,j],delta[i,j],seconds[i,j]])
    with (folder/"summary.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["framework","final_train_mse","enneuro_minus_reference_pct","total_s","s_per_epoch","samples_per_s","enneuro_time_over_reference"])
        for i, name in enumerate(names):
            row = [name,loss[i,-1],delta[i,-1],total[i],total[i]/len(epochs),
                   cfg["samples"]*len(epochs)/total[i],total[0]/total[i]]
            w.writerow(row)
            print(*row)
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,"axes.labelcolor":INK,
                         "text.color":INK, "axes.unicode_minus":False,"svg.fonttype":"path"})
    dataset = "Car Behavioral Cloning" if cfg["dataset"] == "car" else "DonkeyCar"
    caption = (f"ResNet18   /   {dataset}   /   {cfg['samples']:,} 张图像   /   "
               f"Batch {cfg['batch']}   /   SGD {cfg['lr']:g}   /   {cfg['gpu'].split(',')[0].replace('NVIDIA GeForce ', '')}")
    def header(fig, title):
        fig.text(.075,.923,title,fontsize=21,weight="bold")
        fig.text(.075,.865,caption,color=MUTED,fontsize=11)
    def save(fig, stem):
        for ext in ("png","svg"):
            fig.savefig(folder/(stem+"."+ext),dpi=180,facecolor="white")
        plt.close(fig)
    fig = plt.figure(figsize=(13,7.6))
    header(fig,"转向角回归  |  训练损失与相对差")
    ax = fig.add_axes([.098,.48,.57,.29])
    diff = fig.add_axes([.098,.16,.57,.19])
    for a in (ax,diff):
        polish(a)
        a.set_xlim(.75,len(epochs)+.25)
        a.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=10))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
    ax.set_title("每轮训练 MSE",loc="left",fontsize=12,pad=12)
    marker = ["o","s","^","D"]
    exponent = int(np.floor(np.log10(max(abs(delta).max(), 1e-12))))
    factor = 10.**exponent
    diff.axhline(0,color="#778C9C",lw=1)
    for i, name in enumerate(names):
        ax.plot(epochs,loss[i],color=COLORS[i],lw=[4,2.7,2,1.4][i],
                ls=["-","--","-.",":"][i],marker=marker[i],ms=7,markevery=(i,4),zorder=3+i)
        if i:
            diff.plot(epochs,delta[i]/factor,color=COLORS[i],marker=marker[i],ms=5,lw=1.6)
        ypos=.753-.124*i
        fig.text(.714,ypos,name,color=COLORS[i],weight="bold",fontsize=13)
        fig.text(.714,ypos-.043,f"{loss[i,-1]:.10f}",fontsize=12)
        if i:
            fig.text(.844,ypos-.043,f"{delta[i,-1]:+.3e}%",fontsize=10,color=COLORS[i])
    fig.text(.714,.811,"末轮 MSE 与 EnNeuro 相对差",weight="bold")
    diff.set_title(f"EnNeuro 相对各框架的差值  (×10^{exponent} %)",loc="left",fontsize=12,pad=10)
    diff.set_xlabel("Epoch")
    fig.text(.714,.23,"相对差 = (EnNeuro − 对照) / 对照",fontsize=10,color=MUTED)
    fig.text(.714,.188,"正值表示 EnNeuro 的 MSE 更高。",fontsize=10,color=MUTED)
    note = "四条曲线近乎重合，标记交错显示。 " if np.max(abs(delta)) < .1 else ""
    fig.text(.075,.067,"TensorFlow 2.1 在 GPU 上用 gather + matmul 实现卷积，未使用默认 cuDNN 卷积。",fontsize=10,color=MUTED)
    fig.text(.075,.025,note+"每轮取所有等大小批次的更新前 MSE 均值。",fontsize=10,color=MUTED)
    if archives:
        fig.text(.714,.145,f"损失取 {len(trials)} 次独立运行的逐轮中位数。",fontsize=10,color=MUTED)
    save(fig,"loss")
    fig = plt.figure(figsize=(12,6.7))
    header(fig,f"转向角回归  |  {len(epochs)} 轮训练总耗时")
    ax = fig.add_axes([.095,.19,.85,.59])
    polish(ax)
    bars = ax.bar(names,total,width=.56,color=COLORS)
    if archives:
        ax.errorbar(range(len(names)),total,yerr=[total-lo,hi-total],fmt="none",
                    ecolor=INK,capsize=7,linewidth=1.5)
    ax.set_ylim(0,hi.max()*1.27)
    ax.set_ylabel("总耗时（秒）",labelpad=10)
    for i,(bar, t) in enumerate(zip(bars,total)):
        x = bar.get_x()+bar.get_width()/2
        ax.annotate(f"{t:.2f} s",(x,hi[i]),xytext=(0,22),textcoords="offset points",ha="center",fontsize=15,weight="bold")
        label = f"{lo[i]:.2f} – {hi[i]:.2f} s" if archives else f"{t/len(epochs):.3f} s / epoch"
        ax.annotate(label,(x,hi[i]),xytext=(0,5),textcoords="offset points",ha="center",fontsize=10,color=MUTED)
    fig.text(.075,.085,"TensorFlow 2.1 在 GPU 上用 gather + matmul 实现卷积，耗时仅代表此实现。",color=INK,fontsize=10)
    timing_note = f"柱高为 {len(trials)} 次总耗时的中位数，误差线表示最小值至最大值。" if archives else "单次运行，预热后重新初始化。"
    fig.text(.075,.04,timing_note+"计入数据上传、前向、反向和 SGD 更新，排除读取、预处理和预热。",color=MUTED,fontsize=10)
    save(fig,"training_time")



