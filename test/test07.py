import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog

def preprocess_ecg_image(image_path):
    """
    Preprocess the ECG image for better contour extraction.
    This includes converting the image to grayscale, thresholding, and edge detection.
    """
    # Load the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply Gaussian blur to smooth the image and reduce noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Apply adaptive thresholding to make the lines more distinct
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Apply edge detection using Canny to detect diagram edges
    edges = cv2.Canny(thresh, 50, 150)

    return edges

def extract_and_save_diagrams(edges, img_color, output_dir):
    """
    Detect and extract ECG diagrams based on contours, then save them as separate images.
    """
    # Find contours in the edge-detected image
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area (largest first), assuming larger contours are the diagrams
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Set the number of diagrams we expect to process (e.g., 3)
    diagram_count = 3

    # Iterate over the largest contours (diagrams)
    for i, contour in enumerate(contours[:diagram_count], start=1):
        # Get the bounding box around the contour
        x, y, w, h = cv2.boundingRect(contour)

        # Crop the image to the bounding box
        cropped_diagram = img_color[y:y+h, x:x+w]

        # Save the cropped diagram to a file
        diagram_filename = os.path.join(output_dir, f"ecg_diagram_{i}.png")
        cv2.imwrite(diagram_filename, cropped_diagram)
        print(f"Saved ECG diagram {i} as {diagram_filename}")

def select_file():
    """
    Open a file dialog for the user to select an ECG image file.
    """
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
    return file_path

def main():
    """
    Main function to select the ECG image file, process it, and save separated diagrams.
    """
    print("Please select an ECG image file containing multiple diagrams.")
    image_path = select_file()
    
    if not image_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {image_path}...")
    
    # Load the original image in color (for saving separate diagrams)
    img_color = cv2.imread(image_path)

    # Preprocess the image to highlight the ECG diagrams
    edges = preprocess_ecg_image(image_path)

    # Create an output directory to save the separated diagrams
    output_dir = os.path.splitext(image_path)[0] + "_separated_diagrams"
    os.makedirs(output_dir, exist_ok=True)

    # Extract and save each ECG diagram as a separate image
    extract_and_save_diagrams(edges, img_color, output_dir)
    
    print("Diagrams have been successfully separated and saved.")

if __name__ == "__main__":
    main()
