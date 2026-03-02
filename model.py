from tensorflow.keras.layers import Dense, Dropout, Flatten, Activation, Conv2D, BatchNormalization, MaxPooling2D, \
    Reshape, Input, Concatenate, Layer
from tensorflow.keras.models import Sequential, Model
from keras import layers
import tensorflow as tf


class CostVolumeLayer(layers.Layer):
    """
    Cost Volume Layer for image stitching.

    This implementation is inspired by the one presented in:
    Nie, L., Lin, C., Liao, K., Liu, M., & Zhao, Y. (2020).
    "A view-free image stitching network based on global homography."
    Journal of Visual Communication and Image Representation, 73, 102950.
    doi:10.1016/j.jvcir.2020.102950.
    """

    def __init__(self, search_range, **kwargs):
        super(CostVolumeLayer, self).__init__(**kwargs)
        self.search_range = search_range

    def build(self, input_shape):
        super(CostVolumeLayer, self).build(input_shape)

    def call(self, inputs):
        c1, warp = inputs

        _, h, w, channels = c1.shape
        print(c1.shape)
        if channels != 128:
            raise ValueError("channels != 128.")

        padded_lvl = tf.pad(warp,
                            [[0, 0], [self.search_range, self.search_range], [self.search_range, self.search_range],
                             [0, 0]])
        max_offset = self.search_range * 2 + 1

        cost_vol = []
        for y in range(0, max_offset):
            for x in range(0, max_offset):
                slice = tf.slice(padded_lvl, [0, y, x, 0], [-1, h, w, -1])
                cost = tf.reduce_mean(c1 * slice, axis=3, keepdims=True)
                cost_vol.append(cost)
        cost_vol = tf.concat(cost_vol, axis=3)
        cost_vol = tf.nn.leaky_relu(cost_vol, alpha=0.1)

        return cost_vol


class NormalizeLayer(Layer):
    def call(self, x):
        return tf.nn.l2_normalize(x, axis=3)


def cnn_block(depth):
    return Sequential([
        Conv2D(depth, 3, 1),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D()
    ])


def get_model():
    img_A_inp = Input((128, 128, 2), name='img_A_inp')

    cnn = Sequential([
        Reshape((128, 128, 1)),
        cnn_block(64),
        cnn_block(64),
        cnn_block(128),
        Conv2D(128, 3, 1),
        BatchNormalization(),
        Activation('relu')
    ])

    feature_vector_A = NormalizeLayer()(cnn(img_A_inp[..., :1]))
    feature_vector_B = NormalizeLayer()(cnn(img_A_inp[..., 1:]))

    cost = CostVolumeLayer(16)([feature_vector_A, feature_vector_B])

    def Corner(cost):
        model = Sequential([
            Conv2D(512, 3, 1),
            BatchNormalization(),
            Activation('relu'),

            Conv2D(512, 3, 1),
            BatchNormalization(),
            Activation('relu'),

            Conv2D(512, 3, 1),
            BatchNormalization(),
            Activation('relu'),

            Flatten(),

            Dense(1024),
            Activation('relu'),

            Dropout(0.5),

            Dense(2)
        ])

        return model(cost)

    corner_1 = Corner(cost)
    corner_2 = Corner(cost)
    corner_3 = Corner(cost)
    corner_4 = Corner(cost)

    output = Concatenate()([corner_1, corner_2, corner_3, corner_4])

    model = Model(inputs=[img_A_inp], outputs=output)

    return model
