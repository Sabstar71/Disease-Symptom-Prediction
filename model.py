# train_model.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
import pickle
import json
import re
from collections import defaultdict

# Load your dataset
df = pd.read_csv("dataset.csv")  # Columns: Symptom, weight

# Clean data
df.dropna(inplace=True)
df = df[df['Symptom'].str.strip() != '']

# Create symptom synonyms dictionary
symptom_synonyms = {
    # Heart/Chest related
    'chest_pain': ['chest pain', 'heart pain', 'heart attack', 'cardiac pain', 'chest discomfort', 'heartburn'],
    'shortness_of_breath': ['shortness of breath', 'difficulty breathing', 'breathlessness', 'dyspnea', 'can\'t breathe'],
    'fast_heart_rate': ['fast heart rate', 'rapid heartbeat', 'tachycardia', 'heart racing', 'palpitations'],
    
    # Head related
    'headache': ['headache', 'head pain', 'migraine', 'head ache', 'head hurting'],
    'dizziness': ['dizziness', 'lightheaded', 'vertigo', 'feeling faint', 'unsteady'],
    
    # Stomach/Abdominal related
    'stomach_pain': ['stomach pain', 'abdominal pain', 'belly ache', 'tummy pain', 'stomachache'],
    'nausea': ['nausea', 'feeling sick', 'queasy', 'sick to stomach', 'upset stomach'],
    'vomiting': ['vomiting', 'throwing up', 'puking', 'sick', 'nausea with vomiting'],
    
    # Fever related
    'high_fever': ['high fever', 'fever', 'temperature', 'hot', 'burning up', 'feverish'],
    'mild_fever': ['mild fever', 'low fever', 'slight fever', 'warm', 'elevated temperature'],
    
    # Fatigue/Weakness
    'fatigue': ['fatigue', 'tired', 'exhausted', 'weak', 'lethargy', 'no energy'],
    'weakness_in_limbs': ['weakness in limbs', 'weak arms', 'weak legs', 'muscle weakness', 'can\'t move'],
    
    # Respiratory
    'cough': ['cough', 'coughing', 'dry cough', 'wet cough', 'hacking cough'],
    'continuous_sneezing': ['continuous sneezing', 'sneezing', 'allergies', 'runny nose'],
    
    # Pain related
    'joint_pain': ['joint pain', 'arthritis', 'joint ache', 'bone pain', 'joint stiffness'],
    'back_pain': ['back pain', 'backache', 'lower back pain', 'spine pain'],
    'neck_pain': ['neck pain', 'stiff neck', 'cervical pain', 'neck stiffness'],
    
    # Skin related
    'skin_rash': ['skin rash', 'rash', 'hives', 'skin irritation', 'red spots'],
    'itching': ['itching', 'itchy', 'pruritus', 'skin itching', 'scratching'],
    
    # Digestive
    'diarrhoea': ['diarrhoea', 'diarrhea', 'loose stools', 'watery stools', 'stomach upset'],
    'constipation': ['constipation', 'can\'t poop', 'hard stools', 'bowel problems'],
    
    # Mental/Emotional
    'anxiety': ['anxiety', 'worried', 'nervous', 'panic', 'stress'],
    'depression': ['depression', 'sad', 'down', 'hopeless', 'depressed mood']
}

def extract_keywords(text):
    """Extract keywords from natural language text"""
    text = text.lower().strip()
    
    # Remove common words and punctuation
    stop_words = {'i', 'am', 'having', 'have', 'been', 'feeling', 'experiencing', 'suffering', 'from', 'with', 'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    words = re.findall(r'\b\w+\b', text)
    keywords = [word for word in words if word not in stop_words and len(word) > 2]
    
    return keywords

def find_symptom_matches(keywords, symptom_synonyms):
    """Find matching symptoms based on keywords and synonyms"""
    matches = []
    
    for symptom, synonyms in symptom_synonyms.items():
        # Check if any keyword matches the symptom or its synonyms
        for keyword in keywords:
            if keyword in symptom or any(keyword in synonym for synonym in synonyms):
                matches.append(symptom)
                break
    
    return matches

def calculate_symptom_similarity(user_text, dataset_symptoms, vectorizer):
    """Calculate similarity between user text and dataset symptoms"""
    # Vectorize user text
    user_vec = vectorizer.transform([user_text])
    
    # Vectorize dataset symptoms
    dataset_vecs = vectorizer.transform(dataset_symptoms)
    
    # Calculate cosine similarity
    similarities = cosine_similarity(user_vec, dataset_vecs)[0]
    
    return similarities

def categorize_disease(symptom, weight):
    """Categorize disease based on symptom weight"""
    if weight >= 6:
        return "Serious_Condition"
    elif weight >= 4:
        return "Moderate_Condition"
    else:
        return "Mild_Condition"

# Create enhanced dataset with synonyms
enhanced_symptoms = []
enhanced_weights = []

for _, row in df.iterrows():
    symptom = row['Symptom']
    weight = row['weight']
    
    # Add original symptom
    enhanced_symptoms.append(symptom)
    enhanced_weights.append(weight)
    
    # Add synonyms if available
    if symptom in symptom_synonyms:
        for synonym in symptom_synonyms[symptom]:
            enhanced_symptoms.append(synonym)
            enhanced_weights.append(weight)

# Create enhanced dataframe
enhanced_df = pd.DataFrame({
    'Symptom': enhanced_symptoms,
    'weight': enhanced_weights
})

# Create disease categories
enhanced_df["Disease"] = enhanced_df.apply(lambda row: categorize_disease(row['Symptom'], row['weight']), axis=1)

# TF-IDF Vectorizer for similarity calculations
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
X = vectorizer.fit_transform(enhanced_df["Symptom"])
y = enhanced_df["Disease"]

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Save components
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("disease_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save symptom synonyms for later use
with open("symptom_synonyms.json", "w") as f:
    json.dump(symptom_synonyms, f)

# Create comprehensive disease-medicine mapping with specific prescriptions
disease_medicine = {
    "Serious_Condition": {
        "general": "🚨 URGENT: Consult a doctor immediately!",
        "medicines": [
            "Prescription medications may be required",
            "Emergency medical attention recommended",
            "Do not self-medicate for serious conditions"
        ],
        "symptom_specific": {
            "chest_pain": {
                "medicines": ["Nitroglycerin (prescription)", "Aspirin 325mg", "Emergency services: 911"],
                "instructions": "Stop activity, sit down, call emergency services immediately"
            },
            "shortness_of_breath": {
                "medicines": ["Albuterol inhaler (prescription)", "Oxygen therapy if available"],
                "instructions": "Seek immediate medical attention, use rescue inhaler if prescribed"
            },
            "diarrhoea": {
                "medicines": ["Loperamide (Imodium)", "Oral rehydration salts", "Probiotics"],
                "instructions": "Stay hydrated, avoid dairy, seek medical care if severe"
            }
        }
    },
    "Moderate_Condition": {
        "general": "⚠️ Monitor symptoms closely",
        "medicines": [
            "Over-the-counter medications recommended",
            "Rest and hydration important",
            "Seek medical care if symptoms worsen"
        ],
        "symptom_specific": {
            "headache": {
                "medicines": ["Acetaminophen (Tylenol)", "Ibuprofen (Advil)", "Aspirin"],
                "instructions": "Take with food, avoid alcohol, rest in dark room"
            },
            "mild_fever": {
                "medicines": ["Acetaminophen (Tylenol)", "Ibuprofen (Advil)", "Cool compresses"],
                "instructions": "Stay hydrated, rest, monitor temperature"
            },
            "cough": {
                "medicines": ["Dextromethorphan (Robitussin)", "Guaifenesin (Mucinex)", "Honey"],
                "instructions": "Stay hydrated, use humidifier, avoid dairy"
            },
            "stomach_pain": {
                "medicines": ["Pepto-Bismol", "Antacids (Tums)", "Simethicone (Gas-X)"],
                "instructions": "Avoid spicy foods, eat bland diet, rest"
            },
            "nausea": {
                "medicines": ["Dimenhydrinate (Dramamine)", "Meclizine (Bonine)", "Ginger"],
                "instructions": "Eat small meals, avoid strong smells, rest"
            },
            "fatigue": {
                "medicines": ["Multivitamins", "Iron supplements (if deficient)", "B-complex vitamins"],
                "instructions": "Get adequate sleep, exercise moderately, eat balanced diet"
            },
            "joint_pain": {
                "medicines": ["Ibuprofen (Advil)", "Acetaminophen (Tylenol)", "Topical pain relievers"],
                "instructions": "Rest affected joints, apply ice/heat, gentle stretching"
            },
            "back_pain": {
                "medicines": ["Ibuprofen (Advil)", "Acetaminophen (Tylenol)", "Topical pain relievers"],
                "instructions": "Rest, gentle stretching, proper posture, avoid heavy lifting"
            },
            "skin_rash": {
                "medicines": ["Hydrocortisone cream", "Calamine lotion", "Antihistamines (Benadryl)"],
                "instructions": "Keep area clean and dry, avoid scratching, cool compresses"
            },
            "itching": {
                "medicines": ["Hydrocortisone cream", "Antihistamines (Benadryl)", "Calamine lotion"],
                "instructions": "Avoid scratching, cool compresses, wear loose clothing"
            }
        }
    },
    "Mild_Condition": {
        "general": "💚 Home care recommended",
        "medicines": [
            "Natural remedies and rest",
            "Over-the-counter medications if needed",
            "Monitor for any worsening"
        ],
        "symptom_specific": {
            "dizziness": {
                "medicines": ["Ginger tea", "Rest", "Hydration"],
                "instructions": "Sit or lie down, avoid sudden movements, stay hydrated"
            },
            "mild_fever": {
                "medicines": ["Rest", "Hydration", "Cool compresses"],
                "instructions": "Stay hydrated, rest, monitor temperature"
            },
            "constipation": {
                "medicines": ["Fiber supplements", "Prune juice", "Stool softeners"],
                "instructions": "Increase fiber intake, stay hydrated, exercise"
            },
            "continuous_sneezing": {
                "medicines": ["Antihistamines (Claritin)", "Nasal saline spray", "Honey"],
                "instructions": "Avoid allergens, use air purifier, stay hydrated"
            },
            "weakness_in_limbs": {
                "medicines": ["Rest", "Gentle stretching", "Multivitamins"],
                "instructions": "Rest affected limbs, gentle exercise, balanced nutrition"
            }
        }
    }
}

with open("disease_medicine.json", "w") as f:
    json.dump(disease_medicine, f)

print("✅ Enhanced model with medicine prescriptions saved successfully.")
print(f"Trained on {len(enhanced_df)} symptoms (including synonyms)")
print(f"Disease categories: {list(disease_medicine.keys())}")
print(f"Available symptom synonyms: {len(symptom_synonyms)} categories")
print("💊 Medicine prescriptions added for specific symptoms!")
