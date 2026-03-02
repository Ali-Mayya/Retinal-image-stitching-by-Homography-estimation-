import os
import cv2
import numpy as np
from DLT import find_homography
from matplotlib import pyplot as plt
from Func_Fusion_Blender import blend_images
from PIL import Image
output_path = "Stiched_crops/Stiched_displayed_images  # Use a relative path
# Ensure the directory exists; if not, create it
if not os.path.exists(output_path):
    os.makedirs(output_path)

w,h =304,304

def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    print("load_image", image.shape)
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_LANCZOS4)
    return np.clip(image * 1.8, 0, 255)


def centralize_image(image, output_size=(w, h)):
    """
    This function centralizes a 128x128 image in a 512x512 frame.
    The image will be resized to 128x128 and then placed in the center of a 512x512 frame.
    """
    x_offset = (output_size[0] - 128) // 2
    y_offset = (output_size[1] - 128) // 2

    image = cv2.resize(image, (128, 128))

    # Create a blank frame of the desired output size (512x512)
    frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.uint8)

    # Place the resized image in the center of the frame
    frame[y_offset:y_offset + 128, x_offset:x_offset + 128] = image

    return frame


def preprocess_inputs(input_1_images_path, input_2_images_path):
    input_1_image_names = sorted(os.listdir(input_1_images_path))
    input_2_image_names = sorted(os.listdir(input_2_images_path))

    prepared_inputs = []
    for input_1_name, input_2_name in zip(input_1_image_names, input_2_image_names):
        input_1 = load_image(os.path.join(input_1_images_path, input_1_name))
        input_2 = load_image(os.path.join(input_2_images_path, input_2_name))
        print("image input shape",input_1.shape)
        inputs = np.stack((input_1, input_2), axis=2)
        print("stack input  shape",inputs.shape)
        prepared_inputs.append(inputs)
        print("prepraed input shape ", np.array(prepared_inputs).shape)
    return np.array(prepared_inputs)


def show_results(predictions, input_1_images, input_2_images):
    src_points = np.array([
        [73, 73],
        [201, 73],
        [73, 201],
        [201, 201]
    ])

    # Initialize a counter for saving images
    counter = 9

    for i, (distances, img_1, img_2) in enumerate(zip(predictions, input_1_images, input_2_images), start=1):
        distances = distances.reshape(4, 2)
        final_points = src_points + distances

        hom = find_homography(src_points, final_points)
        hom = hom.astype(np.float32)

        img_1 = centralize_image(img_1)
        img_2 = centralize_image(img_2)
        img_2 = cv2.warpPerspective(img_2, hom, (w, h))

        stiched_img = np.maximum(img_1, img_2)
        plt.imshow(stiched_img )
        plt.show()

        stiched_img_pil = Image.fromarray(stiched_img.astype(np.uint8))  # Ensure the data type is uint8
        print("stiched_img", stiched_img.shape)

        plt.imshow(stiched_img)
        plt.show()

        # Save the image
        # stiched_img_pil.save(os.path.join(output_path, f'count_{counter}.png'))

        fig = plt.figure(figsize=(15, 6))

        plt.subplot(1, 3, 1)
        plt.title("input 1")
        plt.imshow(img_1)
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.title("input 2")
        plt.imshow(img_2)
        plt.axis('off')
        stiched_img = np.maximum(img_1, img_2)
        plt.subplot(1, 3, 3)
        plt.title(f"result image {i}")
        plt.imshow(stiched_img)
        plt.axis('off')

        plt.show()

        # Save the figure with the counter in the file name


        # Convert numpy array to a PIL image
        stiched_img_pil = Image.fromarray(stiched_img.astype(np.uint8))  # Ensure the data type is uint8

        plt.savefig(os.path.join(output_path, f'fig_count_{counter}.png'))

        # Save the image
        stiched_img_pil.save(os.path.join(output_path, f'count_{counter}.png'))
        fig.savefig(os.path.join(output_path, f'count_{counter}.png'))
        plt.close(fig) # Close the figure to prevent it from being shown in the script
        #
        # Increment the counter for the next image
        counter += 1
