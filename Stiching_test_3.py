import os
import cv2
import numpy as np
from DLT import find_homography
from matplotlib import pyplot as plt
from PIL import Image
from model import get_model  # Assuming get_model() is from your model

# Output directory for saving the stitched images
output_path = "Stiched_final"
if not os.path.exists(output_path):
    os.makedirs(output_path)

# Resize target dimensions for individual images and the final stitched image
w, h = 192, 192
stitched_w, stitched_h = 192, 192  # Final stitched image size (192x128)

# Load and preprocess images
def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    print("load_image", image.shape)
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_LANCZOS4)
    return np.clip(image * 1.8, 0, 255)

def centralize_image(image, output_size=(stitched_w, stitched_h)):
    """
    Centralizes a 128x128 image into a frame with the specified output size (default 192x128).
    The image will be resized to 128x128 and placed in the center of the frame.
    """
    # Resize the image to 128x128
    image_resized = cv2.resize(image, (128, 128))

    # Create a blank frame of the specified output size
    frame = np.zeros((output_size[0], output_size[1], 3), dtype=np.uint8)

    # Calculate the offsets to center the image
    x_offset = (output_size[1] - 128) // 2
    y_offset = (output_size[0] - 128) // 2

    # Place the resized image in the center of the frame
    frame[y_offset:y_offset + 128, x_offset:x_offset + 128] = image_resized

    return frame

def preprocess_inputs(img_1, img_2):
    """
    Prepares a pair of images for model input.
    img_1: First image (already loaded as an array)
    img_2: Second image (already loaded as an array)

    Returns: Numpy array of prepared image pair ready for model input.
    """
    # Ensure the images are the correct size (128x128)
    img_1 = load_image(img_1)
    img_2 = load_image(img_2)


    # Convert both images to grayscale (only 2 channels)
    # img_1_gray = cv2.cvtColor(img_1, cv2.COLOR_RGB2GRAY)
    # img_2_gray = cv2.cvtColor(img_2, cv2.COLOR_RGB2GRAY)
    print(img_1.shape)

    # Stack the images along the last axis to form the pair (shape: 128, 128, 2)
    inputs = np.stack((img_1, img_2), axis=2)  # Shape (128, 128, 2)
    print(inputs.shape)

    # Return the prepared input for the model (batch size of 1)
    return np.array([inputs])  # Shape (1, 128, 128, 2)


def show_results(predictions, img_1, img_2, src_points=np.array([
    [73, 73],
    [201, 73],
    [73, 201],
    [201, 201]
])):
    """
    Takes two input images, applies the homography transformation, and returns the stitched pair.
    predictions: The model's predicted homography distances.
    img_1: First input image.
    img_2: Second input image.
    src_points: The coordinates of the source points (default is set).
    Returns the stitched image.
    """

    # Reshape predictions and calculate final points after displacement
    distances = predictions.reshape(4, 2)
    final_points = src_points + distances

    # Compute the homography matrix
    hom = find_homography(src_points, final_points)
    hom = hom.astype(np.float32)

    img_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2RGB)
    img_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2RGB)

    img_1 = centralize_image(img_1)
    img_2 = centralize_image(img_2)
    img_2 = cv2.warpPerspective(img_2, hom, (w, h))

    # Apply the homography to warp img_2 onto the plane of img_1
    # img_2_warped = cv2.warpPerspective(img_2, hom, (img_1.shape[1], img_1.shape[0]))

    # Stitch the two images by taking the maximum of both (this blends overlapping areas)
    stitched_img = np.maximum(img_1, img_2)
    print(stitched_img.shape, img_2.shape)

    # Resize the stitched image to the final size (192x128)
    # stitched_img_resized = cv2.resize(stitched_img, (stitched_w, stitched_h))

    # Convert to PIL image to save or display
    stitched_img_pil = Image.fromarray(stitched_img.astype(np.uint8))

    # Display the result
    fig = plt.figure(figsize=(15, 6))

    plt.subplot(1, 3, 1)
    plt.title("input 1")
    plt.imshow(img_1)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("input 2")
    plt.imshow(img_2)
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("stitched image")
    plt.imshow(stitched_img_pil)
    plt.axis('off')

    plt.show()

    return stitched_img_pil  # Return the stitched image as PIL object

def crop_stitched_pair(image):
    """
    This function takes a stitched image inside a frame and crops out the non-zero pixels.

    image: The input image (frame) with zeros around the stitched pair.

    Returns: The cropped image with the stitched pair in RGB format.
    """
    # Find the non-zero pixels (non-background)
    non_zero_pixels = cv2.findNonZero(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

    if non_zero_pixels is not None:
        # Get the bounding box for the non-zero pixels
        x, y, w, h = cv2.boundingRect(non_zero_pixels)

        # Crop the image using the bounding box coordinates
        cropped_image = image[y:y + h, x:x + w]
    else:
        # If no non-zero pixels are found, return the original image
        cropped_image = image

    # Convert the cropped image to RGB
    cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)

    return cropped_image

def visualize_image(image):
    """
    This function visualizes the cropped image and also shows its shape.
    """
    # Visualize the image using matplotlib
    plt.imshow(image)
    plt.axis('off')  # Hide the axes
    plt.show()

    # Print the shape of the cropped image
    print(f"The shape of the cropped image is: {image.shape}")



# Load model
model = get_model()
checkpoint_path = './FBF_Homography_CNN_checkpoint.h5'
model.load_weights(checkpoint_path)

# Load the two images to be stitched (as numpy arrays)
input_img1 = "Genenrated_pairs_phone_2026/training/input1/000002.jpg"
input_img2 = "Genenrated_pairs_phone_2026/training/input2/000002.jpg"

# Check if the images exist before processing
if not os.path.exists(input_img1) or not os.path.exists(input_img2):
    print(f"Error: One or both image paths are incorrect. Check the file paths.")
else:
    # Preprocess the images for the model
    prepared_inputs = preprocess_inputs(input_img1, input_img2)

    # Get predictions from the model (using the preprocessed images)
    predictions = model.predict(prepared_inputs)

    # Use the show_results function to stitch the images
    stitched_img_pil = show_results(predictions[0], cv2.imread(input_img1), cv2.imread(input_img2))

    # Optionally, save the stitched image
    stitched_img_pil.save(os.path.join(output_path, 'stitched_image.png'))


# Example usage
stitched_img_np = np.array(stitched_img_pil)
stitched_image_rgb = cv2.cvtColor(stitched_img_np, cv2.COLOR_BGR2RGB)  # Convert to RGB for correct visualization
print(stitched_image_rgb.shape)
# Crop out the non-zero region
cropped_stitched_image = crop_stitched_pair(stitched_image_rgb)

# Visualize the cropped stitched image
visualize_image(cropped_stitched_image)
