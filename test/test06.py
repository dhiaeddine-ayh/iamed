import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def preprocess_ecg_image(image_path):
    """
    Preprocess the ECG image for better contour extraction.
    Apply thresholding and edge detection.
    """
    # Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply adaptive thresholding for better contrast
    adaptive_thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 11, 2)

    # Morphological transformations to clean up small noise
    kernel = np.ones((3, 3), np.uint8)
    cleaned_img = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)

    return cleaned_img

def extract_ecg_diagrams(cleaned_img, original_img):
    """
    Find and extract individual ECG diagrams from the preprocessed image.
    Return list of bounding boxes and cropped images.
    """
    # Find contours from the cleaned image
    contours, _ = cv2.findContours(cleaned_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area (to prioritize larger diagrams)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    ecg_diagrams = []
    for contour in contours:
        # Get bounding box for each contour
        x, y, w, h = cv2.boundingRect(contour)
        # Crop the original image to extract the diagram
        ecg_diagram = original_img[y:y+h, x:x+w]
        ecg_diagrams.append((ecg_diagram, contour, (x, y, w, h)))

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

    # Load the original image in color for cropping and grayscale for processing
    img_color = cv2.imread(image_path)
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Preprocess the image to clean it up for contour detection
    cleaned_img = preprocess_ecg_image(image_path)
    
    # Extract individual ECG diagrams (returns cropped images and their bounding boxes)
    ecg_diagrams = extract_ecg_diagrams(cleaned_img, img_color)
    
    if not ecg_diagrams:
        print("No ECG diagrams detected. Exiting.")
        return

    # Generate output directory
    output_dir = os.path.splitext(image_path)[0] + "_separated_diagrams"
    os.makedirs(output_dir, exist_ok=True)

    # Process each diagram separately
    for i, (diagram_img, contour, bbox) in enumerate(ecg_diagrams, start=1):
        # Extract coordinates from the contour
        coordinates = extract_coordinates(contour)
        
        # Save each diagram's coordinates to a separate CSV file
        csv_path = os.path.join(output_dir, f"ecg_diagram_{i}.csv")
        save_coordinates_to_csv(coordinates, csv_path)

        # Save the individual ECG diagram image
        diagram_path = os.path.join(output_dir, f"ecg_diagram_{i}.png")
        cv2.imwrite(diagram_path, diagram_img)
        print(f"ECG diagram {i} saved at {diagram_path}")

        # Draw bounding box on the original image for visualization (optional)
        x, y, w, h = bbox
        cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Save the final image with bounding boxes around the diagrams
    final_output_path = os.path.join(output_dir, "final_output_with_rectangles.png")
    cv2.imwrite(final_output_path, img_color)
    print(f"Final image with rectangles saved at {final_output_path}")

    print("Processing complete!")

if __name__ == "__main__":
    main()
