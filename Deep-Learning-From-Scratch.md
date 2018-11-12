# 1. Basic Concept
* 2 types of problem : **Regression, Classification**
* According to the type of problem output layer differs

   -  Regression :

      identity function for output layer

      MSE(Mean Squared Error) for loss function
![mse](https://user-images.githubusercontent.com/21074396/48365508-79827d80-e6ee-11e8-9261-1e1b25ceb669.gif)

  
   - Classification :

      Softmax function for output layer (converts value into probability)

      CEE(Cross Entropy Error) for loss function

      softmax layer is sometimes omitted for inferencing since softmax function is monotonically increasing function

  ![softmax](https://user-images.githubusercontent.com/21074396/48363003-3ae9c480-e6e8-11e8-9e8d-505fc38c6a32.jpg)

![ce](https://user-images.githubusercontent.com/21074396/48364720-80a88c00-e6ec-11e8-9b6a-0ea88a975595.png)

![nn](https://user-images.githubusercontent.com/21074396/48362150-5b188400-e6e6-11e8-9d90-c9701f97f9ca.png)
* Training is done in order to minimize the value of loss function

  (Loss function value is the guidance for training since the accuracy doesn't change according to the minor change of weight or bias)
* Forward Propagation : inferencing process using learned weight

# 2. Back Propagation
## Background
* Problem of Numerical Differentiation
    - Rounding Error
    - Not the real gradient value, instead gradient between f(x) and f(x+h)
* Use Analytic Differentiation (y = x^2 --> dy/dx = 2x)
## Back Propagation
* Shorten time for gradient computation (compared to numerical gradient computation)
* Based on Chain Rule
* Move from right to left in computation graph
* Only focus on local computation