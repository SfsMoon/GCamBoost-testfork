#!/usr/bin/env python3
"""Round 2: UNet-sized layers (conv3x3 320->320, Linear 320->640->1280->2560->320) as
int8 / a16w8, each with per-channel (pc) and per-tensor (pt) weight scales.
Writes qtest2/*.tflite; needs tensorflow.
"""
import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, tensorflow as tf
tf.random.set_seed(2); np.random.seed(2)
inp=tf.keras.Input((32,32,320),batch_size=1)
x=tf.keras.layers.Conv2D(320,3,padding='same',name='c3')(inp)          # UNet-level conv 320->320
t=tf.keras.layers.Reshape((1024,320))(x)
t=tf.keras.layers.Dense(640,name='lin_up')(t)                          # 320 -> 640 (like the 640x(320+4) section)
t=tf.keras.layers.Dense(1280,name='lin_1280')(t)
t=tf.keras.layers.Dense(2560,name='lin_2560')(t)                       # 1280 -> 2560
t=tf.keras.layers.Dense(320,name='lin_out')(t)
m=tf.keras.Model(inp,t)
for l in m.layers:
    ws=l.get_weights()
    if ws: l.set_weights([np.random.randn(*w.shape).astype(np.float32)*(0.03 if w.ndim>1 else 0.1) for w in ws])
def rep():
    for _ in range(8): yield [np.random.rand(1,32,32,320).astype(np.float32)]
os.makedirs('qtest2',exist_ok=True)
for name,ops,pc in [('big_int8_pc',tf.lite.OpsSet.TFLITE_BUILTINS_INT8,True),('big_int8_pt',tf.lite.OpsSet.TFLITE_BUILTINS_INT8,False),
                    ('big_a16w8_pc',tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,True),
                    ('big_a16w8_pt',tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,False)]:
    c=tf.lite.TFLiteConverter.from_keras_model(m); c.optimizations=[tf.lite.Optimize.DEFAULT]; c.representative_dataset=rep
    c.target_spec.supported_ops=[ops]
    if not pc: c._experimental_disable_per_channel=True
    try:
        open(f'qtest2/{name}.tflite','wb').write(c.convert()); print(name,'ok',os.path.getsize(f'qtest2/{name}.tflite'))
    except Exception as e: print(name,'FAIL',str(e)[:300])
