import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
import tensorflow as tf
import numpy as np
from PIL import Image

PATH_RESNET = "best.pt"
PATH_VGG = "best_vgg_model.h5"
PATH_CONVNEXT = "convnext_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOADED_MODELS = {}

CLASS_NAMES = ["Real Image", "AI-Generated Image"]

def load_resnet():
    print("Loading ResNet...")
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 2)
        
        checkpoint = torch.load(PATH_RESNET, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        return f"Error loading ResNet: {e}"

def load_convnext():
    print("Loading ConvNeXt...")
    try:
        model = models.convnext_tiny(weights=None)
        
        n_inputs = 768
        n_hidden = 512
        model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_inputs, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(n_hidden, 2)
        )
        
        checkpoint = torch.load(PATH_CONVNEXT, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        return f"Error loading ConvNeXt: {e}"

def load_vgg_tf():
    print("Loading VGG...")
    try:
        model = tf.keras.models.load_model(PATH_VGG)
        return model
    except Exception as e:
        return f"Error loading VGG: {e}"

transform_pytorch = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def preprocess_tensorflow(image):
    image = image.resize((224, 224))
    img_array = np.array(image)
    img_array = img_array / 255.0  
    img_array = np.expand_dims(img_array, axis=0) 
    return img_array

def format_initial_state_html():
    return """
    <div style="
        text-align: center; 
        padding: 40px; 
        border: 2px dashed #424247; 
        border-radius: 8px; 
        background-color: #27272A; 
        opacity: 0.8;
    ">
        <h3 style="color: #F5F5F5; font-size: 18px; margin: 0;">Waiting for Input...</h3>
        <p style="color: #F5F5F5; margin-top: 5px;">Upload an image and click Submit. <br>The results will be displayed here.</p>
    </div>
    """

def format_result_html(model_name, label, confidence):
    if confidence >= 80:
        color = "#22c55e"  
        message = "Very Sure"
    elif confidence >= 60:
        color = "#eab308" 
        message = "Fairly Sure"
    else:
        color = "#ef4444"  
        message = "Not Sure"

    if label == "Real Image":
        main_color = "#059669"      
    else:
        main_color = "#dc2626"      

    html_code = f"""
    <div style="
        text-align: center; 
        padding: 20px; 
        border: 2px solid {color}; 
        border-radius: 15px; 
        background-color: #27272A;
    ">
        <h3 style="color: #F5F5F5; margin-bottom: 5px;">Model: {model_name}</h3>
        <div style="
          display: flex;
          justify-content: center;
          align-items: center;
        ">
          <p style="color: {main_color}; font-size: 24px; margin: 10px 0 10px 4px;">{label}</p>
        </div>
        
        <div style="font-size: 48px; font-weight: bold; color: {color};">
            {confidence:.2f}%
        </div>
        
        <p style="color: {color}; font-weight: bold; margin-top: 5px;">({message})</p>
    </div>
    """
    return html_code

def format_error_html(error_msg):
    return f"""
    <div style="text-align: center; padding: 20px; border: 2px solid red; border-radius: 10px; background-color: #fee2e2;">
        <h3 style="color: red;">Something went wrong</h3>
        <p style="color: #B91C1C>{error_msg}</p>
    </div>
    """

def format_loading_html():
    return """
    <div class="loading-box" style="
        text-align: center; 
        padding: 20px; 
        border: 2px solid #6B7280; 
        border-radius: 15px; 
        background-color: #27272A;
    ">
        <h3 style="color: #6B7280; margin-bottom: 5px;">Status</h3>
        <h2 style="color: #1F2937; font-size: 24px; margin: 10px 0;">Analyzing Image...</h2>
        
        <div style="font-size: 48px; font-weight: bold; color: #6B7280;">
            ...
        </div>
        
        <p style="color: #6B7280; font-weight: bold; margin-top: 5px;">Please wait...</p>
    </div>
    """

def predict(image, model_choice):
    if image is None:
        yield format_error_html("Please upload an image.")
        return
    
    yield format_loading_html()

    try:  
      image = image.convert("RGB")
      model = None

      if model_choice not in LOADED_MODELS:
          loaded = None 
          
          if model_choice == "ResNet18":
              loaded = load_resnet()
          elif model_choice == "ConvNeXt":
              loaded = load_convnext()
          elif model_choice == "VGG":
              loaded = load_vgg_tf()
          else:
              return format_error_html(f"Model Unrecognized: {model_choice}")

          if isinstance(loaded, str):
              return format_error_html(loaded)

          if loaded is None:
              return format_error_html("Failed to load model (Internal Error)")
              
          LOADED_MODELS[model_choice] = loaded
      
      model = LOADED_MODELS[model_choice]

      if "ConvNeXt" in model_choice:
          img_tensor = transform_pytorch(image).unsqueeze(0).to(DEVICE)
          with torch.no_grad():
              outputs = model(img_tensor)
              probs = torch.softmax(outputs, dim=1)
              pred_idx = torch.argmax(probs).item()
              confidence = probs[0][pred_idx].item() * 100

      elif "ResNet18" in model_choice:
          img_tensor = transform_pytorch(image).unsqueeze(0).to(DEVICE)
          with torch.no_grad():
              outputs = model(img_tensor)
              probs = torch.softmax(outputs, dim=1)
              pred_idx = torch.argmax(probs).item()
              confidence = probs[0][pred_idx].item() * 100
      
      else:
          img_array = preprocess_tensorflow(image)
          preds = model.predict(img_array)
          
          if preds.shape[-1] > 1: 
              probs = tf.nn.softmax(preds[0]).numpy()
              pred_idx = np.argmax(probs)
              confidence = np.max(probs) * 100
          else: 
              score = float(preds[0][0])
              if score < 0.5:
                  pred_idx = 0
                  confidence = (1 - score) * 100
              else:
                  pred_idx = 1
                  confidence = score * 100

      label = CLASS_NAMES[pred_idx]

      print(f"\nModel: {model_choice} | Prediksi: {label} ({confidence:.2f}%)")
        
      yield format_result_html(model_choice, label, confidence)

    except Exception as e:
        return format_error_html(f"Terjadi kesalahan saat prediksi: {str(e)}")

css = """
.container { max-width: 900px; margin: auto; }
.header { text-align: center; margin-bottom: 20px; }
.header h1 { font-size: 3em; color: #4F46E5; font-weight: bold; }
.header p { font-size: 1.2em; color: #6B7280; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}
.loading-box {
    animation: pulse 1.5s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}
"""

with gr.Blocks(title="Joko Vision") as app:
    gr.HTML(f"<style>{css}</style>")

    gr.HTML("""
    <div class="header">
        <h1>JOKO VISION</h1>
        <p>Real vs AI-Generated Image Detector</p>
    </div>
    """)
    
    with gr.Row():
        # Kolom Kiri (Input)
        with gr.Column():
            model_selector = gr.Dropdown(
                choices=["ConvNeXt", "ResNet18", "VGG"],
                value="ConvNeXt",
                label="Choose Model Architecture"
            )
            
            input_image = gr.Image(type="pil", label="Input Image")
            submit_btn = gr.Button("Submit", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_display = gr.HTML(label="Result", value=format_initial_state_html())

    submit_btn.click(
        fn=predict,
        inputs=[input_image, model_selector],
        outputs=output_display
    )

if __name__ == "__main__":
    app.launch()