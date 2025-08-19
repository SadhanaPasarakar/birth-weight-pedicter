from flask import Flask, request, jsonify, render_template
import pandas as pd 
import pickle 
app = Flask(__name__) ## Define end point 

def get_cleaned_data(form_data):
     gestation = float(form_data['gestation'])
     parity=int(form_data['parity'])
     age =float(form_data['age'])
     height=float(form_data['height'])
     weight=float(form_data['weight'])
     smoke=float(form_data['smoke'])

     cleaned_data = {"gestation": gestation,
                     "parity":parity,
                     "age":age,
                     "height":height,
                     "weight":weight,
                     "smoke": smoke
                    }
     
     return cleaned_data
@app.route('/', methods = ["GET"])
def home():
     return render_template('index.html')

@app.route("/predict", methods = ['POST']) 
def get_prediction(): #Get data from user 
    

        baby_data_form = request.form #convert the data in dataframe 
        baby_data_cleaned = get_cleaned_data(baby_data_form)


        baby_df = pd.DataFrame([baby_data_cleaned])
        
        #load machin learning trained model 
        with open("model/model.pkl", 'rb') as obj: 
            model = pickle.load(obj) #make prediction on userdata 


        prediction = model.predict(baby_df) 
        prediction = round(float(prediction),2) # return response in json format 
        response = {'Prediction': prediction} 
        return render_template("index.html", prediction = prediction)
    
    
if __name__ == '__main__' : 
    app.run(debug = True)



# @app.route("/predict", methods=['POST'])
# def get_prediction():
#     try:
#         baby_data = request.get_json()

#         # Convert JSON to DataFrame
#         baby_df = pd.DataFrame([baby_data])

#         # Force numeric conversion
#         baby_df = baby_df.apply(pd.to_numeric, errors='coerce')

#         # Load trained model
#         with open("model/model.pkl", 'rb') as obj:
#             model = pickle.load(obj)

#         # Make prediction
#         prediction = model.predict(baby_df)
#         prediction = round(float(prediction), 2)

#         return jsonify({"Prediction": prediction})

#     except Exception as e:
#         return jsonify({"error": str(e)})
