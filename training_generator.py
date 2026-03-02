import os
import cv2
import numpy as np
from random import randint
from keras.utils import Sequence
from tensorflow.keras.utils import img_to_array


class Generator(Sequence):
    def __init__(self, inputs_path, batch_size=10, image_size=(128, 128)):
        self.input_dir1 = os.path.join(inputs_path, 'input1')
        self.input_dir2 = os.path.join(inputs_path, 'input2')
        self.label_dir = os.path.join(inputs_path, 'shift')

        self.batch_size = batch_size
        self.image_size = image_size

        self.images1 = sorted(os.listdir(self.input_dir1))
        self.images2 = sorted(os.listdir(self.input_dir2))
        self.labels = sorted(os.listdir(self.label_dir))

        self.indexes = np.arange(len(self.images1))
        self.on_epoch_end()

    # def apply_gaussian_noise(self, imagem, desvio_padrao):
    #     altura, largura, canais = imagem.shape
    #     ruido = np.random.normal(0, desvio_padrao, (altura, largura, canais))
    #     imagem = imagem + ruido
    #     imagem = np.clip(imagem, 0, 255).astype(np.uint8)
    #
    #     return imagem

    # def apply_fundus_blur_filter(self, image, size=128):
    #     image = cv2.resize(image, (size, size))
    #
    #     center = ((size // 2) + randint(-20, 20), (size // 2) + randint(-20, 20))
    #
    #     offset_1 = randint(-20, 20)
    #     offset_2 = randint(-20, 20)
    #     rando = randint(0, 81)
    #     mask = np.zeros((size, size), dtype=np.uint8) + 1 * rando
    #
    #     center_coordinates = (center[0] + randint(-5, 5), center[1] + randint(-5, 5))
    #     startAngle = 0
    #     endAngle = 360
    #     axesLength = (randint(38, 42), randint(35, 42))
    #     angle = randint(0, 360)
    #
    #     cv2.ellipse(mask, center_coordinates, axesLength, angle, startAngle, endAngle, 255, -1)
    #     cv2.circle(mask, (center[0] + offset_1, center[1] + offset_2), (size) // 2, 255, 3)
    #     mask = cv2.GaussianBlur(mask, (51, 51), 600)
    #     image = image.astype(mask.dtype)
    #
    #     darkened_image = cv2.addWeighted(image, 0.5, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 0.5, randint(-140, 60))
    #     image_r = self.apply_gaussian_noise(darkened_image, 3)
    #     image_r = cv2.cvtColor(image_r, cv2.COLOR_BGR2GRAY)

        return image_r

    def __len__(self):
        return int(np.ceil(len(self.images1) / float(self.batch_size)))

    def on_epoch_end(self):
        np.random.shuffle(self.indexes)

    def __getitem__(self, idx):
        batch_start = idx * self.batch_size
        batch_end = (idx + 1) * self.batch_size

        batch_indexes = self.indexes[batch_start:batch_end]

        batch_images1 = [self.images1[i] for i in batch_indexes]
        batch_images2 = [self.images2[i] for i in batch_indexes]
        batch_labels = [self.labels[i] for i in batch_indexes]

        X, y = [], []

        for i in range(len(batch_images1)):
            img_path1 = os.path.join(self.input_dir1, batch_images1[i])
            img_path2 = os.path.join(self.input_dir2, batch_images2[i])
            label_path = os.path.join(self.label_dir, batch_labels[i])

            img1 = cv2.imread(img_path1)
            img1 = img_to_array((self.img1 / 127.5) - 1.0)

            img2 = cv2.imread(img_path2)
            img2 = img_to_array((self.img2 / 127.5) - 1.0)

            combined_img = np.concatenate([img1, img2], axis=-1)

            label = np.load(label_path)

            X.append(combined_img)
            y.append(label)

        return np.array(X), np.array(y)
