import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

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

def extract_diagrams(processed_img, original_img):
    """
    Extract contours from the processed image, crop each diagram and return them.
    """
    contours, _ = cv2.findContours(processed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by size to prioritize large diagrams
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    diagrams = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cropped_diagram = original_img[y:y+h, x:x+w]
        diagrams.append((cropped_diagram, contour))

    return diagrams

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
    Main function to process ECG diagrams from a single image and save each separately.
    """
    print("Please select an ECG image file.")
    image_path = select_file()

    if not image_path:
        print("No file selected. Exiting.")
        return

    print(f"Processing {image_path}...")

    # Load original image in color for saving cropped diagrams
    img_color = cv2.imread(image_path)
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Preprocess the image for better contour extraction
    processed_img = preprocess_image(image_path)

    # Extract diagrams and their contours
    diagrams = extract_diagrams(processed_img, img_color)

    if not diagrams:
        print("No diagrams detected.")
        return

    # Create output folder
    output_dir = os.path.splitext(image_path)[0] + "_diagrams_output"
    os.makedirs(output_dir, exist_ok=True)

    # Process each diagram separately
    for i, (diagram_img, contour) in enumerate(diagrams, start=1):
        # Extract and save coordinates to CSV
        coordinates = extract_coordinates(contour)
        csv_path = os.path.join(output_dir, f"diagram_{i}.csv")
        save_csv(coordinates, csv_path)

        # Save cropped diagram image
        diagram_path = os.path.join(output_dir, f"diagram_{i}.png")
        cv2.imwrite(diagram_path, diagram_img)
        print(f"Diagram {i} saved at {diagram_path}")

    print("Processing complete!")

if __name__ == "__main__":
    main()
