import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def preprocess_ecg_image(image_path):
    """
    Preprocess the ECG image for better contour extraction.
    Apply adaptive thresholding and edge detection.
    """
    # Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply adaptive thresholding for better contrast
    adaptive_thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 11, 2)

    # Use morphological transformations to clean up noise
    kernel = np.ones((3, 3), np.uint8)
    cleaned_img = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)

    # Detect edges using Canny edge detection
    edges = cv2.Canny(cleaned_img, 50, 150)
    
    return edges

def extract_ecg_diagrams(edges, img):
    """
    Find and extract multiple ECG diagrams from the edge-detected image.
    Returns a list of bounding boxes (ROIs) representing different diagrams.
    """
    # Find contours from the edge-detected image
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area (largest first) to prioritize larger diagrams
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    ecg_diagrams = []
    for contour in contours:
        # Get bounding box of the contour
        x, y, w, h = cv2.boundingRect(contour)
        # Crop the image to get the individual ECG diagram
        ecg_diagram = img[y:y+h, x:x+w]
        ecg_diagrams.append((ecg_diagram, contour, (x, y)))

    return ecg_diagrams

def extract_coordinates(contour):
    """
    Extract (x, y) coordinates from a contour.
    """
    coordinates = []
    for point in contour:
        x, y = point[0]
        coordinates.append([x, y])

    # Sort by x-axis to maintain order
    coordinates.sort(key=lambda coord: coord[0])

    return coordinates

def save_coordinates_to_csv(coordinates, output_csv_path):
    """
    Save the list of coordinates to a CSV file.
    """
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])  # CSV header
        writer.writerows(coordinates)
    
    print(f"Coordinates saved to {output_csv_path}")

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
    
    # Load the original image (in grayscale for processing, and in color for visualization)
    img_color = cv2.imread(image_path)  # For cropping and visualizing
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Preprocess the image to clean it up for contour detection
    edges = preprocess_ecg_image(image_path)
    
    # Extract individual ECG diagrams (returns cropped images and their bounding boxes)
    ecg_diagrams = extract_ecg_diagrams(edges, img_color)
    
    if not ecg_diagrams:
        print("No ECG diagrams detected. Exiting.")
        return

    # Generate output directory
    output_dir = os.path.splitext(image_path)[0] + "_ecg_output"
    os.makedirs(output_dir, exist_ok=True)

    # Process each diagram separately
    for i, (diagram_img, contour, origin) in enumerate(ecg_diagrams, start=1):
        # Extract coordinates from the contour
        coordinates = extract_coordinates(contour)
        
        # Save each diagram's coordinates to a separate CSV file
        csv_path = os.path.join(output_dir, f"ecg_diagram_{i}.csv")
        save_coordinates_to_csv(coordinates, csv_path)

        # Save the individual ECG diagram image
        diagram_path = os.path.join(output_dir, f"ecg_diagram_{i}.png")
        cv2.imwrite(diagram_path, diagram_img)
        print(f"ECG diagram {i} saved at {diagram_path}")

        # Optional: Visualize the bounding box on the original image
        x, y = origin
        cv2.rectangle(img_color, (x, y), (x + diagram_img.shape[1], y + diagram_img.shape[0]), (0, 255, 0), 2)

    # Save the original image with rectangles around the detected diagrams
    final_output_path = os.path.join(output_dir, "final_output_with_rectangles.png")
    cv2.imwrite(final_output_path, img_color)
    print(f"Final image with rectangles saved at {final_output_path}")

    print("Processing complete!")

if __name__ == "__main__":
    main()
