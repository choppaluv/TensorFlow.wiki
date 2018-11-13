# 1. Basic Concept
* 2 types of problem : **Regression, Classification**
* According to the type of problem output layer differs

   -  Regression :

      identity function for output layer

      MSE(Mean Squared Error) for loss function

       ![mse](https://user-images.githubusercontent.com/21074396/48392465-df9eed00-e74e-11e8-8641-f4d480882245.png)

  
   - Classification :

      Softmax function for output layer (converts value into probability)

      CEE(Cross Entropy Error) for loss function

      softmax layer is sometimes omitted for inferencing since softmax function is monotonically increasing function

     ![softmax](https://user-images.githubusercontent.com/21074396/48363003-3ae9c480-e6e8-11e8-9e8d-505fc38c6a32.jpg)

     ![cee](https://user-images.githubusercontent.com/21074396/48392624-82f00200-e74f-11e8-8874-36cad95f8ac2.png)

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

  ![chain](https://user-images.githubusercontent.com/21074396/48392888-8cc63500-e750-11e8-858f-479de63fe580.png)

* Move from right to left in computational graph
* Only focus on local computation
## Computational Graph
![computational graph](https://user-images.githubusercontent.com/21074396/48389403-a3fd2680-e740-11e8-87dc-664d59790641.jpeg)
* [Add Node](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch05/layer_naive.py#L23)
![Add Node Back Prop](https://user-images.githubusercontent.com/21074396/48389509-15d57000-e741-11e8-9ea0-5e78006f97c2.jpeg)
* [Multiply Node](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch05/layer_naive.py#L4)
![Multiply node Back prop](https://user-images.githubusercontent.com/21074396/48389473-f76f7480-e740-11e8-819a-6cc87b18dfe2.jpeg)
* [ReLU](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L7)
![ReLU Back Prop](https://user-images.githubusercontent.com/21074396/48389565-5af9a200-e741-11e8-8dd3-e70a35861972.jpeg)
* [Sigmoid](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L25)
![Sigmoid Back Prop](https://user-images.githubusercontent.com/21074396/48389613-9a27f300-e741-11e8-9f2c-9e355f50d31b.jpeg)
* [Affine (XW + B)](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L40)
![Affine Back Prop](https://user-images.githubusercontent.com/21074396/48389637-b461d100-e741-11e8-901b-1fed5ddbaf99.jpeg)
* [Softmax with Loss](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L70)
![Softmax With Loss Back Prop](https://user-images.githubusercontent.com/21074396/48389837-86c95780-e742-11e8-8400-3e81d4a3aeed.jpeg)


# 3. Optimizer
* [SGD(Stochastic Gradient Descent)](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L4)

  ![eq](https://user-images.githubusercontent.com/21074396/48391553-75844900-e74a-11e8-871b-f26c66f27d19.png)
  - Not good for anisotropy function like x^2 + 20y^2

* [Momentum](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L16)

  ![momenutm](https://user-images.githubusercontent.com/21074396/48391705-33a7d280-e74b-11e8-902b-987d623e7d09.png)

  ![momenutm2](https://user-images.githubusercontent.com/21074396/48391722-47533900-e74b-11e8-8eda-dc455256c67b.png)

* [AdaGrad](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L59)
  - Adaptive Gradient
  - learning rate diminishes as learning goes on
  - each parameters can have optimal learning rate

  ![adagrad](https://user-images.githubusercontent.com/21074396/48391858-060f5900-e74c-11e8-91c5-6b3239fecae9.png)

  ![ada](https://user-images.githubusercontent.com/21074396/48391944-5c7c9780-e74c-11e8-9c18-7219e89f3129.png)


* [Adam](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L99)
  - Momentum + AdaGrad

* [Comparison with 1/20 x^2 + y^2](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch06/optimizer_compare_naive.py)
![figure_1](https://user-images.githubusercontent.com/21074396/48392038-d01ea480-e74c-11e8-8fd0-a1a87ecab2a1.png)

* [Comparison with MNIST](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch06/optimizer_compare_mnist.py)
![figure_2](https://user-images.githubusercontent.com/21074396/48392124-30154b00-e74d-11e8-8687-5ed798527b3c.png)


![2dkcqhh](https://user-images.githubusercontent.com/21074396/48391975-774f0c00-e74c-11e8-8e77-3c75fc347cee.gif)



