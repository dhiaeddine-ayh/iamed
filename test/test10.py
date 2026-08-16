import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog

def preprocess_image(image_path):
    """
    Preprocess the ECG image to isolate the diagrams.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply binary threshold to highlight the diagrams
    _, thresholded_img = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY_INV)

    # Morphological operations to remove small noise
    kernel = np.ones((3, 3), np.uint8)
    processed_img = cv2.morphologyEx(thresholded_img, cv2.MORPH_CLOSE, kernel)

    return img, processed_img

def extract_diagrams(processed_img):
    """
    Extract contours of the ECG diagrams.
    """
    contours, _ = cv2.findContours(processed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by size to prioritize large diagrams
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    return contours

def clean_diagram(original_img, contour):
    """
    Create a clean image with just the diagram.
    """
    # Create a blank white image of the same size as the original
    clean_img = np.ones_like(original_img) * 255  # White background

    # Draw only the diagram contour onto the clean image
    cv2.drawContours(clean_img, [contour], -1, 0, 2)  # Draw the diagram in black

    return clean_img

def save_clean_diagrams(original_img, contours, output_dir):
    """
    Save each cleaned ECG diagram as a separate image.
    """
    for i, contour in enumerate(contours, start=1):
        clean_img = clean_diagram(original_img, contour)

        # Save the cleaned diagram
        clean_img_path = os.path.join(output_dir, f"clean_diagram_{i}.png")
        cv2.imwrite(clean_img_path, clean_img)
        print(f"Cleaned diagram {i} saved at {clean_img_path}")

def select_file():
    """
    File dialog to select the ECG image.
    """
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])
    return file_path

def main():
    """
    Main function to process ECG diagrams from a single image and clean them.
    """
    print("Please select an ECG image file.")
    image_path = select_file()

    if not image_path:
        print("No file selected. Exiting.")
        return

    print(f"Processing {image_path}...")

    # Load the original image and preprocess it
    original_img, processed_img = preprocess_image(image_path)

    # Get image dimensions
    height, width = original_img.shape
    print(f"Original image dimensions: Width={width}, Height={height}")

    # Extract contours (ECG diagrams)
    contours = extract_diagrams(processed_img)

    if not contours:
        print("No diagrams detected.")
        return

    # Create output folder
    output_dir = os.path.splitext(image_path)[0] + "_cleaned_output"
    os.makedirs(output_dir, exist_ok=True)

    # Save cleaned diagrams
    save_clean_diagrams(original_img, contours, output_dir)

    print("Processing complete!")

if __name__ == "__main__":
    main()
