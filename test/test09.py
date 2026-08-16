import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog
import random

def preprocess_image(image_path):
    """
    Preprocess the ECG image to make the contours of the diagrams clear.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply binary threshold to highlight the diagrams
    _, thresholded_img = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY_INV)

    # Morphological operations to clean small noise
    kernel = np.ones((3, 3), np.uint8)
    processed_img = cv2.morphologyEx(thresholded_img, cv2.MORPH_CLOSE, kernel)

    return processed_img

def extract_diagrams(processed_img):
    """
    Extract contours from the processed image, return contours and bounding boxes.
    """
    contours, _ = cv2.findContours(processed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by size to prioritize large diagrams
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    return contours

def visualize_diagrams(original_img, contours):
    """
    Visualize each diagram by drawing them in different random colors.
    """
    # Convert grayscale image to color for visualization
    visual_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

    # Assign random colors to each diagram
    for i, contour in enumerate(contours):
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))  # Random color
        cv2.drawContours(visual_img, [contour], -1, color, 2)

    return visual_img

def extract_coordinates(contour):
    """
    Extract (x, y) coordinates from the contour.
    """
    coordinates = []
    for point in contour:
        x, y = point[0]
        coordinates.append([x, y])
    
    # Sort by x for a smoother plot
    coordinates.sort(key=lambda p: p[0])

    return coordinates

def save_csv(coordinates, output_csv_path):
    """
    Save contour coordinates to a CSV file.
    """
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])
        writer.writerows(coordinates)
    print(f"Coordinates saved at {output_csv_path}")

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
    Main function to process ECG diagrams from a single image and visualize them.
    """
    print("Please select an ECG image file.")
    image_path = select_file()

    if not image_path:
        print("No file selected. Exiting.")
        return

    print(f"Processing {image_path}...")

    # Load the original image
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Preprocess the image for better contour extraction
    processed_img = preprocess_image(image_path)

    # Extract contours (ECG diagrams)
    contours = extract_diagrams(processed_img)

    if not contours:
        print("No diagrams detected.")
        return

    # Visualize the diagrams in different colors
    visual_img = visualize_diagrams(img_gray, contours)

    # Create output folder
    output_dir = os.path.splitext(image_path)[0] + "_colored_output"
    os.makedirs(output_dir, exist_ok=True)

    # Save the visualized image
    visual_output_path = os.path.join(output_dir, "colored_diagrams.png")
    cv2.imwrite(visual_output_path, visual_img)
    print(f"Visualized image saved at {visual_output_path}")

    # Save each diagram's coordinates to separate CSV files
    for i, contour in enumerate(contours, start=1):
        coordinates = extract_coordinates(contour)
        csv_path = os.path.join(output_dir, f"diagram_{i}.csv")
        save_csv(coordinates, csv_path)

    print("Processing complete!")

if __name__ == "__main__":
    main()
