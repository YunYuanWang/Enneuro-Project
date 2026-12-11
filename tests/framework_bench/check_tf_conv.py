"""Run inside tf-gpu. Fail on an invalid native convolution or weight gradient."""
import os
from pathlib import Path
import numpy as np

cache = Path(__file__).resolve().parents[2]/"artifacts/framework_bench/cuda_cache"
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CUDA_CACHE_PATH", str(cache))
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import tensorflow as tf

tf.config.experimental.set_memory_growth(tf.config.list_physical_devices("GPU")[0], True)
tf.config.set_soft_device_placement(False)
errors = []
for k,c,d,h,w,s in [(7,3,64,64,128,2),(7,3,64,70,134,2),(3,64,64,18,34,1),
                    (3,256,512,6,10,2),(1,256,512,4,8,2)]:
    with tf.device("/GPU:0"):
        x = tf.ones((32,h,w,c))
        weight = tf.Variable(tf.ones((k,k,c,d)))
        with tf.GradientTape() as tape:
            y = tf.nn.conv2d(x,weight,s,"VALID")
            loss = tf.reduce_mean(y*y)
        g = tape.gradient(loss,weight)
    ref = k*k*c
    a, b = y.numpy(), g.numpy()
    ok = np.allclose(a,ref,rtol=1e-4) and np.allclose(b,2*ref/d,rtol=1e-4)
    print((k,c,d,h,w,s),y.device,"actual",a.mean(),b.mean(),"expected",ref,2*ref/d,"pass",ok)
    if not ok:
        errors.append((k,c,d,h,w,s))
if errors:
    raise SystemExit("Invalid native TensorFlow convolutions: "+str(errors))

