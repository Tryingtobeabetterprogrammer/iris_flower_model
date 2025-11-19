from django.shortcuts import render
from django.http import HttpResponse
from django.conf import settings
import os
import pickle

MODEL_PATH=os.path.join(settings.BASE_DIR,'iris_app','model','iris_model.pkl')
with open(MODEL_PATH,'rb') as f:
    model=pickle.load(f)

# Create your views here.
def home(request):
    result=None
    error=None

    if request.method == 'POST':

        try:
            sl=float(request.POST.get('sepal_length'))
            sw=float(request.POST.get('sepal_width'))
            pl=float(request.POST.get('petal_length'))
            pw=float(request.POST.get('petal_width'))

            pred=model.predict([[sl,sw,pl,pw]])[0]
            species=['Setosa','Versicolor','Virginica']
            result=species[pred]

        except Exception as e:
            error="Invalid input. Please enter valid numerical values."
        except Exception as e:
            error="An error occurred during prediction. Please try again."


    return render(request,'iris_app/home.html',{'result':result,'error':error})