import os
import torch
import torch.nn as nn
import clip
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

class AestheticPredictor(nn.Module):
    """
    A pre-trained Aesthetic Linear Head for CLIP.
    This MLP takes the 512-d CLIP ViT-B/32 embedding and outputs a single aesthetic score.
    """
    def __init__(self, input_dim=512):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1)
        )
        
    def forward(self, x):
        return self.layers(x)

class MediaProcessor:
    def __init__(self, aesthetic_weights_path="aesthetic_model_vit_b_32.pth"):
        # Hardware optimization for M1 MacBook Air (MPS)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using MPS (Apple Silicon GPU)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using CUDA GPU")
        else:
            self.device = torch.device("cpu")
            print("Using CPU")
            
        # Ensure the model is CLIP (ViT-B/32) for balance of accuracy and speed on 8GB/16GB RAM
        print("Loading CLIP ViT-B/32...")
        self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model.eval()
        
        # Load Aesthetic Linear Head
        self.aesthetic_model = AestheticPredictor(input_dim=512)
        self.has_aesthetic_weights = False
        
        if os.path.exists(aesthetic_weights_path):
            try:
                self.aesthetic_model.load_state_dict(torch.load(aesthetic_weights_path, map_location=self.device))
                self.has_aesthetic_weights = True
                print(f"Loaded Aesthetic Weights from {aesthetic_weights_path}")
            except Exception as e:
                print(f"Could not load state dict from {aesthetic_weights_path}: {e}")
        else:
            print(f"Aesthetic weights ({aesthetic_weights_path}) not found. Using CLIP zero-shot fallback.")
            
        self.aesthetic_model.to(self.device).eval()

    def get_categories_features(self, categories):
        """Tokenize and encode the plain English categories once."""
        # Use simple prompt engineering for zero-shot
        prompts = [f"a photo of a {c}" for c in categories]
        text_tokens = clip.tokenize(prompts).to(self.device)
        
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
        return text_features

    def get_fallback_aesthetic_score(self, image_features):
        """
        Calculates a simulated score 1-10 using zero-shot CLIP if the MLP weights are missing.
        """
        prompts = ["a beautiful aesthetically pleasing high quality professional photo", 
                   "an ugly bad quality blurry amateur photo"]
        text_tokens = clip.tokenize(prompts).to(self.device)
        
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            # Calculate similarity
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            good_prob = similarity[0][0].item()
            
            # Scale probability to a 1-10 score 
            score = good_prob * 10.0
            # boost slightly if it's very certain, to make reaching 7.0+ realistic
            if score > 5.0:
                score += (score - 5.0) * 0.5 
            return min(10.0, score)

    def process_image(self, image, text_features, categories, threshold=0.60):
        """
        Process a single image returning category, confidence, and aesthetic score.
        """
        try:
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Get CLIP image features
                image_features = self.clip_model.encode_image(image_input)
                # Normalize feature
                image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Zero-shot classification
                similarity = (100.0 * image_features_norm @ text_features.T).softmax(dim=-1)
                probs = similarity[0]
                
                max_prob, max_idx = probs.max(dim=0)
                confidence = max_prob.item()
                
                if confidence < threshold:
                    category = "_UNCERTAIN"
                else:
                    category = categories[max_idx.item()]
                    
                # Aesthetic Scoring
                if self.has_aesthetic_weights:
                    # Uses the linear head if weights are loaded
                    aesthetic_score = self.aesthetic_model(image_features_norm.float()).item()
                else:
                    # Uses the fallback zero-shot otherwise
                    aesthetic_score = self.get_fallback_aesthetic_score(image_features_norm)
                
                is_best = aesthetic_score > 7.0
                
                return {
                    "category": category,
                    "confidence": confidence,
                    "aesthetic_score": aesthetic_score,
                    "is_best": is_best
                }
        except Exception as e:
            print(f"Error during ML processing: {e}")
            return None
