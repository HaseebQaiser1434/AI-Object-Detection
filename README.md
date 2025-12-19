🤖 YOLOv8 Home Item Detection Web App

An end-to-end AI Object Detection system built using YOLOv8, covering the complete pipeline from dataset preparation and model training to API development and web deployment.

This project demonstrates real-world AI engineering practices, including model training, REST API creation, Swagger documentation, and an interactive web interface.

📌 Project Overview

The goal of this project is to detect home items from images using a custom-trained YOLOv8 model and provide results through:

A FastAPI backend (REST API)

Swagger UI for API testing

A Streamlit web application for end users

🛠️ Tech Stack

Python

YOLOv8 (Ultralytics)

Roboflow (Dataset management)

FastAPI (Backend API)

Swagger UI / OpenAPI

Streamlit (Web UI)

Ngrok (Public API tunneling)

OpenCV, PIL, Matplotlib

🔄 Complete Engineering Workflow

Environment Setup

Installed required libraries

Verified GPU availability using nvidia-smi

Dataset Collection

Downloaded custom dataset from Roboflow

Exported dataset in YOLOv8 format

Model Training

Initialized YOLOv8 pretrained weights

Trained model on custom dataset using GPU

Tuned hyperparameters (epochs, batch size, image size)

Model Evaluation

Tested model on validation and test images

Saved best trained weights (best.pt)

API Development

Built a FastAPI endpoint for image upload

Integrated YOLOv8 inference inside the API

Returned detection results in JSON format

API Documentation

Auto-generated API documentation using Swagger UI

Enabled file upload testing via /docs

Deployment

Exposed FastAPI server publicly using Ngrok

Tested API using Swagger and cURL

Web Application

Developed a Streamlit UI

Image upload & visualization

Bounding box results and object count charts

Clean UI with animations and dark blurred background

🚀 Features

Upload image and detect home items

Bounding boxes with labels

Object count visualization

FastAPI REST endpoint

Swagger documentation

Public API access via Ngrok

User-friendly Streamlit interface



🖥️ Streamlit Web App

Drag & drop image upload

Real-time detection

Visual analytics

Dark UI with minimal blur for readability

📈 Future Improvements

Live webcam detection

Video upload support

Export results (CSV / JSON)

Adjustable confidence threshold

Cloud deployment (Docker / AWS / GCP)

👨‍💻 Author

Haseeb Qaiser
AI & Machine Learning Enthusiast
