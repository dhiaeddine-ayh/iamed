import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def preprocess_ecg_image(img):
    """
    Preprocess the ECG image for better contour extraction.
    1. Apply adaptive thresholding for handling brightness variations.
    2. Use dilation and erosion to clean the image.
    3. Detect edges using Canny edge detection.
    """
    # Apply adaptive thresholding to deal with varying lighting
    adaptive_thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 11, 2)
    
    # Morphological transformations (dilation followed by erosion) to clean noise
    kernel = np.ones((3, 3), np.uint8)
    cleaned_img = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)
    
    # Use Canny edge detection for sharper boundaries
    edges = cv2.Canny(cleaned_img, 50, 150)
    
    return edges

def extract_largest_contour(image_path):
    """
    Process the ECG image, clean it, and extract the largest contour, which is assumed to be the ECG line.
    """
    # Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Preprocess the image to enhance the ECG line
    preprocessed_img = preprocess_ecg_image(img)
    
    # Find contours in the preprocessed image
    contours, _ = cv2.findContours(preprocessed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by area and take the largest one
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
    else:
        largest_contour = None
    
    return largest_contour, img.shape

def extract_coordinates(contour):
    """
    Extract (x, y) coordinates from the contour points.
    """
    coordinates = []
    for point in contour:
        x, y = point[0]
        coordinates.append([x, y])
    
    # Sort coordinates by x-axis to keep them ordered
    coordinates.sort(key=lambda coord: coord[0])
    
    return coordinates

def save_csv(coordinates, output_csv_path):
    """
    Save the extracted ECG coordinates into a CSV file.
    """
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])  # Header for the CSV
        writer.writerows(coordinates)
    
    print(f"CSV file created at {output_csv_path}")

def select_file():
    """
    Open a file dialog to select the ECG image file.
    """
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
    return file_path

def main():
    """
    Main function to handle user interaction, image processing, and CSV saving.
    """
    print("Please select an ECG image file.")
    image_path = select_file()
    
    if not image_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {image_path}...")
    largest_contour, image_shape = extract_largest_contour(image_path)
    
    if largest_contour is None:
        print("No ECG contour detected. Exiting.")
        return
    
    # Generate output directory
    output_dir = os.path.splitext(image_path)[0] + "_ecg_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract coordinates from the largest contour
    coordinates = extract_coordinates(largest_contour)
    
    # Save the coordinates to a CSV file
    csv_path = os.path.join(output_dir, "ecg_cleaned.csv")
    save_csv(coordinates, csv_path)
    
    # Visualize the detected ECG (optional)
    vis_img = np.zeros(image_shape, dtype=np.uint8)
    cv2.drawContours(vis_img, [largest_contour], 0, 255, 1)
    vis_path = os.path.join(output_dir, "ecg_cleaned_visual.png")
    cv2.imwrite(vis_path, vis_img)
    print(f"Visualization saved at {vis_path}")
    
    print("ECG cleaning and conversion to CSV complete!")

if __name__ == "__main__":
    main()
