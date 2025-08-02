# Disease Symptom Prediction System

An AI-powered web application that analyzes user-described symptoms and provides health condition severity assessment and recommendations.

## 🚀 Features

- **Symptom Analysis**: Users can describe their symptoms in natural language
- **AI-Powered Classification**: Uses TF-IDF vectorization and Random Forest classification
- **Severity Assessment**: Categorizes conditions as Mild, Moderate, or Serious
- **Smart Recommendations**: Provides appropriate medical advice based on condition severity
- **Modern UI**: Clean, responsive web interface with error handling

## 📋 Prerequisites

- Python 3.7+
- Required Python packages (see requirements.txt)

## 🛠️ Installation

1. Clone or download the project files
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Usage

### Step 1: Train the Model
First, train the AI model using the provided dataset:
```bash
python model.py
```

This will:
- Load and process the symptom dataset
- Train a Random Forest classifier
- Create TF-IDF vectorizer
- Generate disease-medicine mappings
- Save all components as pickle files

### Step 2: Run the Web Application
Start the Flask web server:
```bash
python main.py
```

The application will be available at `http://localhost:5000`

### Step 3: Use the Application
1. Open your web browser and go to `http://localhost:5000`
2. Describe your symptoms in the text area
3. Click "Analyze Symptoms"
4. View the AI-generated assessment and recommendations

## 📁 Project Structure

```
Disease Symptom Prediction/
├── main.py                 # Flask web application
├── model.py               # Model training script
├── dataset.csv            # Symptom dataset
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── disease_model.pkl     # Trained model (generated)
├── tfidf_vectorizer.pkl  # TF-IDF vectorizer (generated)
├── disease_medicine.json # Medicine mappings (generated)
├── static/
│   └── style.css         # CSS styles
└── templates/
    └── index.html        # HTML template
```

## 🔧 How It Works

### Data Processing
- **Dataset**: Uses a CSV file with symptoms and their severity weights
- **Preprocessing**: Cleans data, removes empty entries
- **Categorization**: Groups symptoms into three severity levels:
  - **Mild Condition**: Weight < 4
  - **Moderate Condition**: Weight 4-5
  - **Serious Condition**: Weight ≥ 6

### Machine Learning Pipeline
1. **Text Vectorization**: TF-IDF vectorizer converts symptom descriptions to numerical features
2. **Classification**: Random Forest classifier predicts condition severity
3. **Recommendations**: Maps predictions to appropriate medical advice

### Web Application
- **Flask Backend**: Handles form submissions and model predictions
- **Error Handling**: Validates input and provides user-friendly error messages
- **Responsive Design**: Works on desktop and mobile devices

## ⚠️ Important Notes

### Medical Disclaimer
This application is for **educational purposes only**. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider.

### Limitations
- The model is trained on a limited dataset
- Predictions are based on symptom severity, not specific diseases
- Recommendations are general and not personalized
- The system does not replace professional medical consultation

## 🐛 Troubleshooting

### Common Issues

1. **"Model not loaded" error**
   - Solution: Run `python model.py` first to generate the model files

2. **Missing dependencies**
   - Solution: Install requirements with `pip install -r requirements.txt`

3. **Port already in use**
   - Solution: Change the port in `main.py` or kill the existing process

### File Dependencies
The application requires these files to be present:
- `tfidf_vectorizer.pkl`
- `disease_model.pkl`
- `disease_medicine.json`

These are generated when you run `model.py`.

## 🔄 Workflow Summary

1. **Data Preparation**: Clean and categorize symptom data
2. **Model Training**: Train TF-IDF + Random Forest pipeline
3. **Web Deployment**: Serve predictions via Flask web app
4. **User Interaction**: Accept symptoms, return severity assessment
5. **Error Handling**: Validate input and provide helpful feedback

## 📈 Future Improvements

- Add more comprehensive symptom-disease mappings
- Implement confidence scores for predictions
- Add user authentication and symptom history
- Integrate with medical databases for more accurate recommendations
- Add multi-language support
- Implement symptom severity scoring algorithms

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the project.

## 📄 License

This project is for educational purposes. Please ensure compliance with local regulations regarding medical software. "# Disease-Symptom-Prediction" 
