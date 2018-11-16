# 1. Basic Concept

![nn](https://user-images.githubusercontent.com/21074396/48362150-5b188400-e6e6-11e8-9d90-c9701f97f9ca.png)

* 2 types of problem : **Regression, Classification**
* According to the type of problem output layer differs

   -  Regression :

      identity function for output layer

      MSE(Mean Squared Error) for loss function

      <img width="175" alt="e 4 1" src="https://user-images.githubusercontent.com/21074396/48418705-4a751600-e799-11e8-8cde-df9f1d5adf47.png">


  
   - Classification :

      Softmax function for output layer (converts value into probability)

      CEE(Cross Entropy Error) for loss function

      softmax layer is sometimes omitted for inferencing since softmax function is monotonically increasing function

      <img width="160" alt="e 3 10" src="https://user-images.githubusercontent.com/21074396/48418316-59a79400-e798-11e8-8db8-e33f88770431.png">

      <br>
      <img width="169" alt="e 4 2" src="https://user-images.githubusercontent.com/21074396/48418845-b6f01500-e799-11e8-9dd4-3f5104cc8411.png">



* Training is done in order to minimize the value of loss function

  (Loss function value is the guidance for training since the accuracy doesn't change according to the minor change of weight or bias)
* Forward Propagation : inferencing process using learned weight

# 2. Back Propagation
## Background
* Problem of Numerical Differentiation
    - Rounding Error
    - Not the real gradient value, instead gradient between f(x) and f(x+h)

       <img width="252" alt="e 4 4" src="https://user-images.githubusercontent.com/21074396/48419139-8492e780-e79a-11e8-8257-6c871dec02ef.png">

* Use Analytic Differentiation (y = x^2 --> dy/dx = 2x)
## Back Propagation
* Shorten time for gradient computation (compared to numerical gradient computation)
* Based on Chain Rule

  <img width="125" alt="e 5 2" src="https://user-images.githubusercontent.com/21074396/48419188-a8eec400-e79a-11e8-9ea1-f418f56632db.png">


* Move from right to left in computational graph
* Only focus on local computation
## Computational Graph

<img width="608" alt="fig 5-5" src="https://user-images.githubusercontent.com/21074396/48591600-085df700-e988-11e8-8cc1-994cef79604c.png">


* [Add Node](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch05/layer_naive.py#L23)

<img width="651" alt="fig 5-9" src="https://user-images.githubusercontent.com/21074396/48591567-d77dc200-e987-11e8-84db-1d875a0efbcf.png">

* [Multiply Node](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch05/layer_naive.py#L4)

<img width="651" alt="fig 5-12" src="https://user-images.githubusercontent.com/21074396/48591531-abfad780-e987-11e8-85eb-f2dc4fccf2ae.png">

* [ReLU](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L7)

<img width="638" alt="fig 5-18" src="https://user-images.githubusercontent.com/21074396/48591476-70f8a400-e987-11e8-9d1d-a75b85d574af.png">

* [Sigmoid](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L25)

<img width="669" alt="fig 5-20" src="https://user-images.githubusercontent.com/21074396/48591443-4575b980-e987-11e8-9b60-8fd5046cd544.png">

* [Affine (XW + B)](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L40)

<img width="650" alt="fig 5-27" src="https://user-images.githubusercontent.com/21074396/48591397-0fd0d080-e987-11e8-9968-059cedbb218f.png">

* [Softmax with Loss](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L70)

<img width="785" alt="fig a-5" src="https://user-images.githubusercontent.com/21074396/48591130-d350a500-e985-11e8-9969-b42c4911ddc7.png">

# 3. Skills related to Learning
## Optimizer
* [SGD(Stochastic Gradient Descent)](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L4)

  <img width="167" alt="e 6 1" src="https://user-images.githubusercontent.com/21074396/48419282-e2273400-e79a-11e8-9739-e56d43822bd7.png">

  - Not good for anisotropy function like 

    <img width="191" alt="e 6 2" src="https://user-images.githubusercontent.com/21074396/48591038-56bdc680-e985-11e8-82bb-5e33f99e9d3e.png">


* [Momentum](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L16)

    <img width="161" alt="e 6 3" src="https://user-images.githubusercontent.com/21074396/48591724-76a2b980-e988-11e8-8865-279b16a8d18e.png">
    <br>
    <img width="130" alt="e 6 4" src="https://user-images.githubusercontent.com/21074396/48591754-a05be080-e988-11e8-9b27-1aa52e778810.png">

* [AdaGrad](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L59)

    <img width="189" alt="e 6 5" src="https://user-images.githubusercontent.com/21074396/48591805-df8a3180-e988-11e8-9e8b-bc7801c8df50.png">
    <br>
    <img width="198" alt="e 6 6" src="https://user-images.githubusercontent.com/21074396/48591849-1a8c6500-e989-11e8-92c9-9b3e11b38a19.png">

  - Adaptive Gradient
  - learning rate diminishes as learning goes on
  - each parameters can have optimal learning rate

  
* [Adam](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/optimizer.py#L99)
  - Momentum + AdaGrad

* [Comparison with 1/20 x^2 + y^2](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch06/optimizer_compare_naive.py)
![figure_1](https://user-images.githubusercontent.com/21074396/48392038-d01ea480-e74c-11e8-8fd0-a1a87ecab2a1.png)

* [Comparison with MNIST](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch06/optimizer_compare_mnist.py)
![figure_2](https://user-images.githubusercontent.com/21074396/48392124-30154b00-e74d-11e8-8687-5ed798527b3c.png)


![2dkcqhh](https://user-images.githubusercontent.com/21074396/48391975-774f0c00-e74c-11e8-8e77-3c75fc347cee.gif)

## Initialize weight
  * select initial weight which can broadly distribute activation values

### Xavier
   * initial value with normal distribution of standard error 1/root(n) 
   
     (n : number of nodes in previous layer)
   * appropriate with activation function like tanh, sigmoid
     cf. He initial value for ReLU activation function (standard error 2/root(n))

## Batch Normalization



