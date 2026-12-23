"""Paper-derived architectures; independently implemented with standard Keras layers."""
import tensorflow as tf
from tensorflow.keras import layers as L
from . import CLASSES

ARCHITECTURES = ('resnet50', 'dbla')
CAM_LAYERS = {'resnet50': 'conv5_block3_out', 'dbla': 'out_relu'}


def attention(features, name, ratio=8):
    channels = int(features.shape[-1])
    regularizer = tf.keras.regularizers.l2(0.001)
    gate = L.GlobalAveragePooling2D(name=name+'_squeeze')(features)
    gate = L.Dense(max(1, channels//ratio), activation='relu', kernel_regularizer=regularizer, name=name+'_reduce')(gate)
    gate = L.Dense(channels, activation='sigmoid', kernel_regularizer=regularizer, name=name+'_expand')(gate)
    return L.Multiply(name=name+'_scale')([features, L.Reshape((1,1,channels))(gate)])


def build(architecture, weights='imagenet', size=224):
    if architecture not in ARCHITECTURES:
        raise ValueError(architecture)
    ctor = tf.keras.applications.ResNet50 if architecture == 'resnet50' else tf.keras.applications.MobileNetV2
    backbone = ctor(include_top=False, weights=weights, input_shape=(size,size,3))
    for layer in backbone.layers:
        layer.trainable = False
    if architecture == 'resnet50':
        x = L.Flatten(name='head_flatten')(backbone.output)
        x = L.Dense(256, activation='relu', name='head_dense')(x)
    else:
        shallow = backbone.get_layer('block_5_add').output
        deep = backbone.output
        a = L.GlobalAveragePooling2D(name='deep_pool')(attention(deep, 'deep_se'))
        b = L.GlobalAveragePooling2D(name='shallow_pool')(attention(shallow, 'shallow_se'))
        x = L.Concatenate(name='feature_fusion')([a,b])
        for width in (512,256):
            x = L.Dense(width, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001), name=f'head_dense_{width}')(x)
            x = L.Dropout(0.5, name=f'head_dropout_{width}')(x)
    logits = L.Dense(len(CLASSES), name='logits')(x)
    out = L.Activation('softmax', name='probabilities')(logits)
    return tf.keras.Model(backbone.input, out, name=architecture)


def unfreeze_tail(model, architecture, count):
    # A flat functional graph supports Grad-CAM and avoids nested-model naming issues.
    # DBLA shallow SE branches interleave with backbone layers in the topological order.
    ctor = tf.keras.applications.ResNet50 if architecture == 'resnet50' else tf.keras.applications.MobileNetV2
    ref = ctor(include_top=False, weights=None, input_shape=tuple(model.input_shape[1:]))
    names = {l.name for l in ref.layers}
    tail = {l.name for l in ref.layers[-count:]} if count else set()
    for layer in model.layers:
        if layer.name in names:
            layer.trainable = layer.name in tail and not isinstance(layer, L.BatchNormalization)
    del ref


def normalize(image, architecture):
    if architecture == 'resnet50':
        return tf.keras.applications.resnet50.preprocess_input(image)
    if architecture == 'dbla':
        return tf.keras.applications.mobilenet_v2.preprocess_input(image)
    raise ValueError(architecture)
