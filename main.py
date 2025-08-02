# main.py
from flask import Flask, render_template, request, flash, jsonify
import pickle
import json
import os
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Required for flash messages

# Check if required files exist
required_files = ["tfidf_vectorizer.pkl", "disease_model.pkl", "disease_medicine.json", "symptom_synonyms.json"]

def load_model_components():
    """Load model components with error handling"""
    try:
        # Check if all required files exist
        for file in required_files:
            if not os.path.exists(file):
                raise FileNotFoundError(f"Required file {file} not found. Please run model.py first.")
        
        # Load model components
        with open("tfidf_vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("disease_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("disease_medicine.json", "r") as f:
            disease_medicine = json.load(f)
        with open("symptom_synonyms.json", "r") as f:
            symptom_synonyms = json.load(f)
        
        print(f"✅ Model components loaded successfully:")
        print(f"   - Vectorizer: {type(vectorizer).__name__}")
        print(f"   - Model: {type(model).__name__}")
        print(f"   - Disease medicine mappings: {len(disease_medicine)} entries")
        print(f"   - Symptom synonyms: {len(symptom_synonyms)} categories")
        
        return vectorizer, model, disease_medicine, symptom_synonyms
    except Exception as e:
        print(f"❌ Error loading model components: {e}")
        return None, None, None, None

def extract_keywords(text):
    """Extract keywords from natural language text"""
    text = text.lower().strip()
    
    # Remove common words and punctuation
    stop_words = {'i', 'am', 'having', 'have', 'been', 'feeling', 'experiencing', 'suffering', 'from', 'with', 'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'my', 'me', 'is', 'are', 'was', 'were', 'will', 'would', 'could', 'should'}
    words = re.findall(r'\b\w+\b', text)
    keywords = [word for word in words if word not in stop_words and len(word) > 2]
    
    return keywords

def find_symptom_matches(keywords, symptom_synonyms):
    """Find matching symptoms based on keywords and synonyms"""
    matches = []
    match_scores = {}
    
    for symptom, synonyms in symptom_synonyms.items():
        score = 0
        # Check if any keyword matches the symptom or its synonyms
        for keyword in keywords:
            if keyword in symptom:
                score += 2  # Direct match gets higher score
            elif any(keyword in synonym for synonym in synonyms):
                score += 1  # Synonym match
            elif any(synonym in keyword for synonym in synonyms):
                score += 1  # Partial match
        
        if score > 0:
            matches.append(symptom)
            match_scores[symptom] = score
    
    return matches, match_scores

def get_medicine_prescription(predicted_disease, matched_symptoms, disease_medicine):
    """Get specific medicine prescription based on disease and symptoms"""
    if predicted_disease not in disease_medicine:
        return {
            "general": "No specific recommendation available.",
            "medicines": [],
            "instructions": "Please consult a healthcare professional."
        }
    
    disease_info = disease_medicine[predicted_disease]
    prescription = {
        "general": disease_info.get("general", ""),
        "medicines": disease_info.get("medicines", []),
        "instructions": "",
        "symptom_specific": {}
    }
    
    # Get symptom-specific prescriptions
    symptom_specific = disease_info.get("symptom_specific", {})
    for symptom in matched_symptoms:
        if symptom in symptom_specific:
            prescription["symptom_specific"][symptom] = symptom_specific[symptom]
    
    # Combine instructions
    all_instructions = []
    for symptom_info in prescription["symptom_specific"].values():
        if "instructions" in symptom_info:
            all_instructions.append(symptom_info["instructions"])
    
    if all_instructions:
        prescription["instructions"] = " | ".join(all_instructions)
    else:
        prescription["instructions"] = "Follow general care instructions and monitor symptoms."
    
    return prescription

def intelligent_symptom_analysis(user_text, vectorizer, model, symptom_synonyms):
    """Intelligent symptom analysis using keywords, synonyms, and similarity"""
    
    # Extract keywords
    keywords = extract_keywords(user_text)
    print(f"🔍 Extracted keywords: {keywords}")
    
    # Find symptom matches
    matches, match_scores = find_symptom_matches(keywords, symptom_synonyms)
    print(f"🎯 Found symptom matches: {matches}")
    print(f"📊 Match scores: {match_scores}")
    
    if not matches:
        # If no direct matches, use cosine similarity
        print("🔄 No direct matches found, using cosine similarity...")
        
        # Get all available symptoms from synonyms
        all_symptoms = []
        for symptom, synonyms in symptom_synonyms.items():
            all_symptoms.append(symptom)
            all_symptoms.extend(synonyms)
        
        # Calculate similarity
        similarities = cosine_similarity(
            vectorizer.transform([user_text]),
            vectorizer.transform(all_symptoms)
        )[0]
        
        # Find best matches
        best_indices = np.argsort(similarities)[-3:]  # Top 3 matches
        best_symptoms = [all_symptoms[i] for i in best_indices]
        best_scores = [similarities[i] for i in best_indices]
        
        print(f"📈 Similarity scores: {dict(zip(best_symptoms, best_scores))}")
        
        # Use the best match for prediction
        if best_scores[-1] > 0.1:  # Threshold for similarity
            best_match = best_symptoms[-1]
            # Find the original symptom category
            for symptom, synonyms in symptom_synonyms.items():
                if best_match in synonyms or best_match == symptom:
                    matches = [symptom]
                    break
    
    # Make prediction based on matches
    if matches:
        # Use the highest scoring match
        best_match = max(matches, key=lambda x: match_scores.get(x, 0))
        print(f"🏆 Best match: {best_match}")
        
        # Transform and predict
        vec = vectorizer.transform([best_match])
        prediction = model.predict(vec)[0]
        
        return prediction, matches, match_scores
    else:
        # Fallback to direct prediction
        vec = vectorizer.transform([user_text])
        prediction = model.predict(vec)[0]
        return prediction, [], {}

# Load model components
vectorizer, model, disease_medicine, symptom_synonyms = load_model_components()

@app.route("/test")
def test():
    """Simple test route"""
    return "Flask app is working!"

@app.route("/debug")
def debug():
    """Debug endpoint to test if the application is working"""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "disease_medicine_loaded": disease_medicine is not None,
        "symptom_synonyms_loaded": symptom_synonyms is not None,
        "available_diseases": list(disease_medicine.keys()) if disease_medicine else [],
        "available_symptoms": list(symptom_synonyms.keys()) if symptom_synonyms else []
    })

@app.route("/", methods=["GET", "POST"])
def index():
    print(f"📥 Request method: {request.method}")
    
    predicted_disease = None
    medicine_prescription = None
    error_message = None
    analysis_details = None

    if request.method == "POST":
        symptoms = request.form.get("symptoms", "").strip()
        print(f"🔍 Received symptoms: '{symptoms}'")
        
        if not symptoms:
            error_message = "Please enter your symptoms."
            print("❌ No symptoms provided")
        elif len(symptoms) < 3:
            error_message = "Please provide more detailed symptoms (at least 3 characters)."
            print("❌ Symptoms too short")
        elif model is None or vectorizer is None:
            error_message = "Model not loaded. Please ensure all model files are present."
            print("❌ Model not loaded")
        else:
            try:
                print(f"🔄 Processing symptoms with intelligent analysis...")
                
                # Use intelligent analysis
                prediction, matches, match_scores = intelligent_symptom_analysis(
                    symptoms, vectorizer, model, symptom_synonyms
                )
                
                print(f"   - Prediction: {prediction}")
                print(f"   - Matched symptoms: {matches}")
                
                predicted_disease = prediction
                
                # Get medicine prescription
                medicine_prescription = get_medicine_prescription(predicted_disease, matches, disease_medicine)
                print(f"   - Medicine prescription: {medicine_prescription['general']}")
                
                # Create analysis details for display
                analysis_details = {
                    "keywords": extract_keywords(symptoms),
                    "matched_symptoms": matches,
                    "match_scores": match_scores
                }
                
            except Exception as e:
                error_message = f"Error processing symptoms: {str(e)}"
                print(f"❌ Error during prediction: {e}")

    print(f"📤 Returning template with: disease={predicted_disease}, prescription={medicine_prescription}, error={error_message}")
    return render_template("index.html", 
                         disease=predicted_disease, 
                         prescription=medicine_prescription,
                         error=error_message,
                         analysis=analysis_details)

if __name__ == "__main__":
    if model is None or vectorizer is None:
        print("❌ Error: Model components not loaded. Please run model.py first.")
    else:
        print("✅ Model loaded successfully. Starting Flask app...")
        print("🌐 Access the application at: http://localhost:5000")
        print("🔧 Debug endpoint available at: http://localhost:5000/debug")
        print("🧪 Test endpoint available at: http://localhost:5000/test")
        app.run(debug=True, host='0.0.0.0', port=5000)
