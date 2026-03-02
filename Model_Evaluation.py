import os
import numpy as np
import cv2
from utlis_4_Evaluation import preprocess_inputs , show_results
from model import get_model

# Paths to input directories
input_1_images_path = "./Genenrated_pairs1/training/input1"
input_2_images_path = "./Genenrated_pairs1/training/input2"
label_path = "./Genenrated_pairs1/training/label"
shift_path = "./Genenrated_pairs1/training/shift"

# Load the model
model = get_model()
checkpoint_path = './FBF_Homography_CNN_checkpoint.h5'
model.load_weights(checkpoint_path)

# Prepare inputs
prepared_inputs = preprocess_inputs(input_1_images_path, input_2_images_path)
predictions = model.predict(prepared_inputs)

print(predictions.shape)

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

# Show results
Stiching_Results = show_results(predictions, input_1_images, input_2_images)

print(f"Prediction shae {Stiching_Results.shape}")
# Load ground truth labels
# Debugging: Print all file paths to check
label_files = os.listdir(label_path)

ground_truth_labels = []
for label_file in label_files:
    label_file_path = os.path.join(label_path, label_file)
    img = cv2.imread(label_file_path, cv2.IMREAD_COLOR)  # Load as RGB (IMREAD_COLOR is the default flag)
    ground_truth_labels.append(img)  #

label_shape = np.asarray(ground_truth_labels).shape
print(f"labels shape{label_shape}")



print(np.max(Stiching_Results))
print(np.max(ground_truth_labels))




# ############################
# Metric 1: Mean Squared Error (MSE)
def calculate_mse(predictions, ground_truth_labels):
    mse_list = []
    for pred, label in zip(predictions, ground_truth_labels):
        mse = np.mean((pred - label) ** 2)
        mse_list.append(mse)
    return mse_list

# ############################
# Metric 2: Root Mean Squared Error (RMSE)
def calculate_rmse(mse_values):
    return [np.sqrt(mse) for mse in mse_values]

# ############################
# Metric 3: Structural Similarity Index (SSIM) (Manual Implementation)
def calculate_ssim(predictions, ground_truth_labels):
    """
    Calculate SSIM for a batch of images with shape (N, 304, 304, 3).
    Normalizes the images to the range [0, 255] before computation if needed.

    Parameters:
        predictions: np.array of predicted images (N, 304, 304, 3)
        ground_truth_labels: np.array of ground truth images (N, 304, 304, 3)

    Returns:
        List of SSIM values for each image pair.
    """
    predictions = np.array(predictions)
    ground_truth_labels = np.array(ground_truth_labels)
    ssim_list = []
    K1, K2 = 0.01, 0.03  # Default constants for SSIM

    # Normalize inputs to the range [0, 255] if they are not already
    def ensure_255_range(image_batch):
        if np.max(image_batch) <= 1:  # Assuming the range is [0, 1]
            return (image_batch * 255).astype(np.uint8)
        elif np.max(image_batch) <= 255:  # Assuming the range is [0, 255]
            return image_batch.astype(np.uint8)
        else:
            raise ValueError("Input images have an unexpected range.")

    # Ensure predictions and ground truth are in the [0, 255] range
    predictions = ensure_255_range(predictions)
    ground_truth_labels = ensure_255_range(ground_truth_labels)

    # Dynamic range for SSIM calculation
    L = 255  # Standard 8-bit images
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    for pred, label in zip(predictions, ground_truth_labels):
        # Convert to grayscale
        pred_gray = cv2.cvtColor(pred.astype(np.float32), cv2.COLOR_RGB2GRAY)
        label_gray = cv2.cvtColor(label.astype(np.float32), cv2.COLOR_RGB2GRAY)

        # Calculate mean and variances
        mu_x = cv2.GaussianBlur(pred_gray, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(label_gray, (11, 11), 1.5)

        sigma_x = cv2.GaussianBlur(pred_gray ** 2, (11, 11), 1.5) - mu_x ** 2
        sigma_y = cv2.GaussianBlur(label_gray ** 2, (11, 11), 1.5) - mu_y ** 2
        sigma_xy = cv2.GaussianBlur(pred_gray * label_gray, (11, 11), 1.5) - mu_x * mu_y

        # Clamp variances to avoid invalid values
        sigma_x = np.maximum(sigma_x, 0)
        sigma_y = np.maximum(sigma_y, 0)

        # Calculate SSIM numerator and denominator
        numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        denominator = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

        # Prevent division by zero or instability
        ssim_map = numerator / np.maximum(denominator, 1e-6)
        ssim = np.mean(ssim_map)

        # Clamp SSIM values to [0, 1] as a safeguard
        ssim = np.clip(ssim, 0, 1)
        ssim_list.append(ssim)

    return ssim_list


# ############################
# Metric 4: Peak Signal-to-Noise Ratio (PSNR)
def calculate_psnr(predictions, ground_truth_labels):
    psnr_list = []
    for pred, label in zip(predictions, ground_truth_labels):
        mse = np.mean((pred - label) ** 2)
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        psnr_list.append(psnr)
    return psnr_list

# ############################

# ############################
# # Metric 5: Corner Alignment Error
def calculate_corner_alignment_error(predictions, ground_truth_labels, image_shape):
    corner_errors = []
    h, w = image_shape[:2]
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]])

    for pred, label in zip(predictions, ground_truth_labels):
        # For simplicity, assuming we're calculating the error in the corners.
        transformed_pred = np.array([pred[0, 0], pred[0, w-1], pred[h-1, 0], pred[h-1, w-1]])
        transformed_true = np.array([label[0, 0], label[0, w-1], label[h-1, 0], label[h-1, w-1]])

        corner_error = np.mean(np.linalg.norm(transformed_pred[:, :2] - transformed_true[:, :2], axis=1))
        corner_errors.append(corner_error)
    return corner_errors


# ############################
# # Metric 6: Mean Absolute Error (MAE)
def calculate_mae(predictions, ground_truth_labels):
    mae_list = []
    for pred, label in zip(predictions, ground_truth_labels):
        mae = np.mean(np.abs(pred - label))
        mae_list.append(mae)
    return mae_list


# ############################

def calculate_mean(values):
    mean_val = sum(values) / len(values)
    return [
        f"{mean_val:.3f}",  # Format to 3 digits after the decimal
        f"{np.std(values):.3f}",
        f"{min(values):.3f}",
        f"{max(values):.3f}"
    ]

print("Average ,Standard Deviation ,Minimum , Maximum")
# # Example usage
mse_values = calculate_mse(Stiching_Results, ground_truth_labels)
print("MSE values for all pairs:", calculate_mean(mse_values))


rmse_values = calculate_rmse(mse_values)
print("RMSE values for all pairs:", calculate_mean(rmse_values))

ssim_values = calculate_ssim(Stiching_Results, ground_truth_labels)
print("SSIM values for all pairs:", calculate_mean(ssim_values))

psnr_values = calculate_psnr(Stiching_Results, ground_truth_labels)
print("PSNR values for all pairs:", calculate_mean(psnr_values))

mae_values = calculate_mae(Stiching_Results, ground_truth_labels)
print("MAE values for all pairs:", calculate_mean(mae_values))


image_shape = (304, 304)  # Assuming image size (height, width)
corner_alignment_errors = calculate_corner_alignment_error(Stiching_Results, ground_truth_labels, image_shape)
print("Corner Alignment Errors for all pairs:", calculate_mean(corner_alignment_errors))

