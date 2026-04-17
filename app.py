import streamlit as st
import os
import time
from pathlib import Path

# Must be the very first Streamlit command
st.set_page_config(page_title="Smart Media Ingest Tool", layout="wide", page_icon="📸")

from engine import MediaProcessor
from utils import extract_image, organize_file

st.title("Smart Media Ingest Tool 📸")
st.markdown("AI-powered categorization & best-take selection. Optimized for Apple Silicon (M1/M2/M3).")

st.sidebar.header("Configuration")
src_path_input = st.sidebar.text_input("Source Folder", "")
dest_path_input = st.sidebar.text_input("Destination Folder", "")

categories_input = st.sidebar.text_area(
    "Categories (Comma-separated)", 
    "Stage performance, Crowd shot, Portrait, Landscape, Architecture"
)

threshold = st.sidebar.slider("Confidence Threshold (< threshold ➔ _UNCERTAIN)", 0.0, 1.0, 0.60, 0.05)

start_button = st.sidebar.button("Start Processing 🚀")

if start_button:
    src_path = src_path_input.strip()
    dest_path = dest_path_input.strip()
    
    if not os.path.isdir(src_path):
        st.sidebar.error("Invalid Source Folder path.")
    elif not os.path.isdir(dest_path):
        st.sidebar.error("Invalid Destination Folder path.")
    else:
        categories = [c.strip() for c in categories_input.split(",") if c.strip()]
        
        # Load models
        with st.spinner("Loading AI Models (CLIP & Aesthetic)... This might take a few seconds."):
            processor = MediaProcessor()
            text_features = processor.get_categories_features(categories)
            
        st.success(f"Models loaded successfully! Using **{str(processor.device).upper()}** for acceleration.")
            
        # Get valid media files
        valid_exts = {'.jpg', '.jpeg', '.png', '.arw', '.cr2', '.nef', '.dng', '.webp', '.tiff'}
        
        # Recursive glob all files
        all_files = list(Path(src_path).rglob('*'))
        media_files = [f for f in all_files if f.is_file() and f.suffix.lower() in valid_exts]
        
        if not media_files:
            st.warning("No valid media files found in the source directory.")
            st.stop()
            
        st.subheader("Processing Gallery")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Create a grid container for displaying images on the fly
        gallery_container = st.container()
        cols = gallery_container.columns(4)
        
        processed_count = 0
        
        for i, file_path in enumerate(media_files):
            status_text.text(f"Processing ({i+1}/{len(media_files)}): {file_path.name}")
            
            # Extract Image / Thumbnail
            img = extract_image(file_path)
            
            if img:
                start_time = time.time()
                res = processor.process_image(img, text_features, categories, threshold)
                inference_time = time.time() - start_time
                
                if res:
                    cat = res["category"]
                    is_best = res["is_best"]
                    score = res["aesthetic_score"]
                    conf = res["confidence"]
                    
                    # File IO (Copy)
                    dest_file = organize_file(file_path, dest_path, cat, is_best)
                    
                    # Gallery Update
                    col = cols[i % 4]
                    with col:
                        # Resize for quick UI render rather than drawing huge images natively
                        display_img = img.copy()
                        display_img.thumbnail((400, 400))
                        
                        st.image(
                            display_img, 
                            caption=f"{file_path.name[:20]}...", 
                            use_container_width=True
                        )
                        st.markdown(f"**Category:** {cat}")
                        st.markdown(f"**Conf:** `{conf:.2f}` | **Score:** `{score:.2f}` {'⭐'*int(is_best)}")
                        st.caption(f"Inference Time: {inference_time*1000:.1f}ms")
                        
            progress_bar.progress((i + 1) / len(media_files))
            
        status_text.success(f"Finished processing {len(media_files)} files!")
        st.balloons()
