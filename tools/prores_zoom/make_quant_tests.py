#!/usr/bin/env python3
"""Build one small SD-UNet-like test net (conv3x3, conv1x1, depthwise, Linear on tokens)
in 4 quantization schemes: int8, a16w8 (int16 act / int8 weights), dynw8 (dynamic
range), fp16. Compile them with tpu_compile to learn how each scheme is packed.

Usage: python3 make_quant_tests.py   (writes qtest/q_*.tflite; needs tensorflow)
"""
import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, tensorflow as tf
tf.random.set_seed(1); np.random.seed(1)
inp=tf.keras.Input((32,32,64),batch_size=1)
x=tf.keras.layers.Conv2D(128,3,padding='same',activation='relu',name='c3')(inp)
x=tf.keras.layers.Conv2D(256,1,activation='relu',name='c1')(x)
x=tf.keras.layers.DepthwiseConv2D(3,padding='same',name='dw')(x)
t=tf.keras.layers.Reshape((1024,256))(x)
t=tf.keras.layers.Dense(512,activation='relu',name='lin1')(t)
t=tf.keras.layers.Dense(320,name='lin2')(t)
m=tf.keras.Model(inp,t)
for l in m.layers:
    ws=l.get_weights()
    if ws: l.set_weights([np.random.randn(*w.shape).astype(np.float32)*(0.05 if w.ndim>1 else 0.1) for w in ws])
def rep():
    for _ in range(16): yield [np.random.rand(1,32,32,64).astype(np.float32)]
def conv(kind):
    c=tf.lite.TFLiteConverter.from_keras_model(m)
    if kind=='int8':
        c.optimizations=[tf.lite.Optimize.DEFAULT]; c.representative_dataset=rep
        c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    elif kind=='a16w8':
        c.optimizations=[tf.lite.Optimize.DEFAULT]; c.representative_dataset=rep
        c.target_spec.supported_ops=[tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
    elif kind=='dynw8':
        c.optimizations=[tf.lite.Optimize.DEFAULT]
    elif kind=='fp16':
        c.optimizations=[tf.lite.Optimize.DEFAULT]; c.target_spec.supported_types=[tf.float16]
    os.makedirs('qtest',exist_ok=True); open(f'qtest/q_{kind}.tflite','wb').write(c.convert())
for k in ('int8','a16w8','dynw8','fp16'):
    try: conv(k); print(k,'ok',os.path.getsize(f'qtest/q_{k}.tflite'))
    except Exception as e: print(k,'FAIL',str(e)[:200])
