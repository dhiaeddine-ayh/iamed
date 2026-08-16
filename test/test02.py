import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def clean_ecg_image(img):
    # Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Apply binary threshold to convert to black and white
    _, binary = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Use morphological operations to close gaps in the lines
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Use Canny edge detection to find sharp edges of the ECG
    edges = cv2.Canny(closed, 50, 150)
    
    return edges

def process_ecg_image(image_path):
    # Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Clean the image using the defined function
    cleaned_img = clean_ecg_image(img)
    
    # Find contours in the cleaned image
    contours, _ = cv2.findContours(cleaned_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by area, descending (to select the main ECG diagram)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    # Take the largest contour (assuming it's the ECG diagram)
    ecg_contour = contours[0] if contours else []
    
    return ecg_contour, img.shape

def extract_coordinates(contour):
    coordinates = []
    for point in contour:
        x, y = point[0]
        coordinates.append([x, y])
    
    # Sort coordinates by x value
    coordinates.sort(key=lambda x: x[0])
    
    return coordinates

def save_csv(coordinates, output_csv_path):
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])  # Header
        writer.writerows(coordinates)
    
    print(f"CSV file created at {output_csv_path}")

def select_file():
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
    return file_path

def main():
    print("Please select an ECG image file.")
    image_path = select_file()
    
    if not image_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {image_path}...")
    ecg_contour, image_shape = process_ecg_image(image_path)
    
    if not ecg_contour:
        print("No ECG contour detected. Exiting.")
        return
    
    # Generate output directory
    output_dir = os.path.splitext(image_path)[0] + "_ecg_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract coordinates from the cleaned contour
    coordinates = extract_coordinates(ecg_contour)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "ecg_cleaned.csv")
    save_csv(coordinates, csv_path)
    
    # Visualize the detected ECG (optional)
    vis_img = np.zeros(image_shape, dtype=np.uint8)
    cv2.drawContours(vis_img, [ecg_contour], 0, 255, 1)
    vis_path = os.path.join(output_dir, "ecg_cleaned_visual.png")
    cv2.imwrite(vis_path, vis_img)
    print(f"Visualization saved at {vis_path}")
    
    print("ECG cleaning and conversion complete!")

if __name__ == "__main__":
    main()
