from flask import Flask, render_template, request
import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import xgboost as xgb

app = Flask(__name__)
data=pd.read_csv('Cleaned_data.csv')


# Load your trained model
model = pickle.load(open('XgboostModel.pkl', 'rb'))



@app.route('/')
def home():
     Countrys = sorted(data['Country'].unique())
     Occupations=sorted(data['Occupation'].unique())
     return render_template('index.html',Countrys=Countrys,Occupations=Occupations)
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       Gender = request.form.get('Gender')
       Country = request.form.get('Country')
       Occupation = request.form.get('Occupation')
       FamilyHistory = int(request.form.get('FamilyHistory'))
       Treatment = int(request.form.get('Treatment'))
       MentalHealthHistory = request.form.get('MentalHealthHistory')
       IncreasingStress = request.form.get('IncreasingStress')
       MoodSwings = request.form.get('MoodSwings')
       SocialWeakness = request.form.get('SocialWeakness')
       CopingStruggles = int(request.form.get('CopingStruggles'))

        # ✅ Do NOT encode manually
       features = pd.DataFrame([[
            Gender, Country, Occupation, FamilyHistory, Treatment,
            MentalHealthHistory, IncreasingStress, MoodSwings,
            SocialWeakness, CopingStruggles
        ]], columns=[
            'Gender','Country','Occupation','FamilyHistory','Treatment',
            'MentalHealthHistory','IncreasingStress','MoodSwings',
            'SocialWeakness','CopingStruggles'
        ])

        # ✅ Let model pipeline handle encoding
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       if prediction == 0:
            result = "No Mental Health issue"
       elif prediction == 1:
            result = "Yes.Mental patient"
       else:
            result = "Maybe.I dont know."

       return render_template('index.html', prediction=result)

    except Exception as e:
        raise e

       
       

















       


if __name__ == '__main__':
    app.run(debug=True)
