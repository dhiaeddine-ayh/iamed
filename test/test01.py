import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def process_ecg_image(image_path):
    # Read the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Apply threshold to isolate the ECG lines
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by area, descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    # Take the top 3 contours (assuming 3 ECG diagrams)
    ecg_contours = contours[:3]
    
    return ecg_contours, img.shape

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
    print("Please select an ECG image file containing multiple diagrams.")
    image_path = select_file()
    
    if not image_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {image_path}...")
    ecg_contours, image_shape = process_ecg_image(image_path)
    
    # Generate output directory
    output_dir = os.path.splitext(image_path)[0] + "_ecg_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each ECG contour
    for i, contour in enumerate(ecg_contours, 1):
        coordinates = extract_coordinates(contour)
        
        # Save CSV
        csv_path = os.path.join(output_dir, f"ecg_{i}.csv")
        save_csv(coordinates, csv_path)
        
        # Visualize the detected ECG (optional)
        vis_img = np.zeros(image_shape, dtype=np.uint8)
        cv2.drawContours(vis_img, [contour], 0, 255, 1)
        vis_path = os.path.join(output_dir, f"ecg_{i}_visual.png")
        cv2.imwrite(vis_path, vis_img)
        print(f"Visualization saved at {vis_path}")
    
    print("Conversion complete!")

if __name__ == "__main__":
    main()