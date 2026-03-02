import os
from matplotlib import pyplot as plt
import cv2
# from tensorflow.keras.

import numpy as np
from utlis import preprocess_inputs, show_results
from DLT import find_homography
from model import get_model

# Paths to input directories
# input_1_images_path = ".Genenrated_pairs1/testing/input1"
# input_2_images_path = ".Genenrated_pairs1/testing/input2"
# label_path ="Genenrated_pairs1/testing/label"
# shift_paht="Genenrated_pairs1/testing/shift"
# input_1_images_path = "./project-directory _2/input1"
# input_2_images_path = "./project-directory _2/input2"


input_1_images_path = "Pairs_Funduscopy_crops/Input1"
input_2_images_path = "Pairs_Funduscopy_crops/Input2"


# Load model
model = get_model()
checkpoint_path = './FBF_Homography_CNN_checkpoint.h5'
model.load_weights(checkpoint_path)


# :print model structure to the console

print("Model Summary :")

model.summary()

# Step 4: Generate a visual representation of the model (optional)
# plot_file = "model_structure.png"
# plot_model(model, to_file=plot_file, show_shapes=True, show_layer_names=True)
# print(f"Model structure diagram saved as {plot_file}")
#

# Prepare inputs
prepared_inputs = preprocess_inputs(input_1_images_path, input_2_images_path)
predictions = model.predict(prepared_inputs)

# Get sorted file names
input_1_image_names = sorted(os.listdir(input_1_images_path))
input_2_image_names = sorted(os.listdir(input_2_images_path))

# Initialize image lists
input_1_images = []
input_2_images = []

# Process images
for input_1_name, input_2_name in zip(input_1_image_names, input_2_image_names):
    img_1_path = os.path.join(input_1_images_path, input_1_name)
    img_2_path = os.path.join(input_2_images_path, input_2_name)

    print(f"Processing: {img_1_path} and {img_2_path}")  # Debugging print

    img_1 = cv2.imread(img_1_path)
    if img_1 is None:
        print(f"Warning: Unable to read {img_1_path}. Skipping...")
        continue
    img_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2RGB)
    # plt.imshow(img_1)

    img_2 = cv2.imread(img_2_path)
    if img_2 is None:
        print(f"Warning: Unable to read {img_2_path}. Skipping...")
        continue
    img_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2RGB)

    input_1_images.append(img_1)
    input_2_images.append(img_2)



    # if (len(input_1_image_names) >= 100):
    #     print("Break ")
    #     break

# Show results
show_results(predictions, input_1_images, input_2_images)
