from flask import Flask, render_template, request, flash, redirect, url_for
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Load model and scaler
model = load_model('model.h5')
scaler = joblib.load('scaler.save') if os.path.exists('scaler.save') else None

# Thresholds
PASS_THRESHOLD = 0.5
HIGH_PERFORMER_THRESHOLD = 0.8

@app.route('/')
def home():
    return render_template('index.html', show_results=False)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect and validate input
        data = {
            'gender': int(request.form.get('gender', 0)),
            'age': int(request.form.get('age', 0)),
            'studytime': int(request.form.get('studytime', 0)),
            'failures': int(request.form.get('failures', 0)),
            'absences': int(request.form.get('absences', 0)),
            'G1': int(request.form.get('G1', 0)),
            'G2': int(request.form.get('G2', 0)),
            'G3': int(request.form.get('G3', 0)),
            'sleep_hours': int(request.form.get('sleep_hours', 0)),
            'diet_quality': int(request.form.get('diet_quality', 0))
        }

        # Preprocess
        input_df = pd.DataFrame([data])
        if scaler:
            numerical_cols = ['age', 'failures', 'absences', 'G1', 'G2', 'G3', 'sleep_hours']
            input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

        # Predict
        prediction = float(model.predict(input_df.values)[0][0])
        
        if prediction >= HIGH_PERFORMER_THRESHOLD:
            result = 'High Performer'
            confidence = f"{prediction * 100:.1f}%"
        elif prediction >= PASS_THRESHOLD:
            result = 'Pass'
            confidence = f"{prediction * 100:.1f}%"
        else:
            result = 'Fail'
            confidence = f"{(1 - prediction) * 100:.1f}%"

        # Generate categorized insights
        insights = generate_insights(data, result, prediction)
        store_prediction(data, result, confidence)

        return render_template('index.html',
                             prediction_result=result,
                             confidence=confidence,
                             insights=insights,
                             show_results=True)

    except Exception as e:
        flash(f"Error: {str(e)}", 'error')
        return redirect(url_for('home'))

def generate_insights(data, result, prediction):
    """Returns categorized insights as a dictionary"""
    avg_grade = (data['G1'] + data['G2'] + data['G3']) / 3
    study_efficiency = avg_grade / max(1, data['studytime'])
    
    insights = {
        'Academic Performance': [],
        'Study Habits': [],
        'Health & Wellness': [],
        'Recommendations': []
    }

    # --- Academic Performance Insights ---
    if avg_grade < 10:
        insights['Academic Performance'].append(
            "Your average grade (%.1f/20) is below passing" % avg_grade)
    elif avg_grade < 14:
        insights['Academic Performance'].append(
            "Your average grade (%.1f/20) is satisfactory" % avg_grade)
    else:
        insights['Academic Performance'].append(
            "Excellent average grade (%.1f/20)" % avg_grade)

    if data['failures'] > 0:
        insights['Academic Performance'].append(
            f"⚠️ {data['failures']} past failure(s) detected")

    # --- Study Habit Insights ---
    if data['studytime'] < 2:
        insights['Study Habits'].append(
            "Very low study time (%d hrs/week)" % data['studytime'])
    elif study_efficiency < 2.5:
        insights['Study Habits'].append(
            "Low study efficiency (%.1f points/hour)" % study_efficiency)
    
    if data['absences'] > 10:
        insights['Study Habits'].append(
            f"High absenteeism ({data['absences']} classes missed)")

    # --- Health & Wellness Insights ---
    if data['sleep_hours'] < 6:
        insights['Health & Wellness'].append(
            f"Severe sleep deprivation ({data['sleep_hours']} hrs/night)")
    elif data['sleep_hours'] < 8:
        insights['Health & Wellness'].append(
            f"Suboptimal sleep ({data['sleep_hours']} hrs/night)")

    if data['diet_quality'] == 0:
        insights['Health & Wellness'].append("Poor nutritional intake")
    elif data['diet_quality'] == 1:
        insights['Health & Wellness'].append("Average diet quality")

    # --- Personalized Recommendations ---
    if result == 'Fail':
        insights['Recommendations'].extend([
            "🚨 Create a structured study plan with teachers",
            "🔍 Identify and address knowledge gaps"
        ])
    elif result == 'Pass':
        insights['Recommendations'].extend([
            "📅 Increase study time by 2-3 hours weekly",
            "🧠 Practice active recall techniques"
        ])
    else:
        insights['Recommendations'].append(
            "🌟 Mentor peers to reinforce your knowledge")

    # Add universal recommendations
    if data['sleep_hours'] < 7:
        insights['Recommendations'].append("💤 Aim for 7-9 hours of nightly sleep")
    if data['diet_quality'] < 2:
        insights['Recommendations'].append("🍎 Incorporate brain foods (nuts, fish, berries)")

    return insights

def store_prediction(data, result, confidence):
    """Logs predictions to CSV"""
    try:
        history = {
            **data,
            'result': result,
            'confidence': confidence,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        log_file = 'prediction_history.csv'
        pd.DataFrame([history]).to_csv(
            log_file, 
            mode='a', 
            header=not os.path.exists(log_file), 
            index=False
        )
    except Exception as e:
        print(f"Failed to log prediction: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)