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
   * Each layer distribute activation value broadly
     - improve learning rate
     - not depends on the initial value
     - get out of overfitting problem
   <img width="647" alt="fig 6-16" src="https://user-images.githubusercontent.com/21074396/48687686-cc37ca00-ec05-11e8-8ebe-f1d0bb04136d.png">

   * normalize values with average = 0, stadard_error = 1

  <img width="207" alt="e 6 7" src="https://user-images.githubusercontent.com/21074396/48687821-74e62980-ec06-11e8-9989-acdcd385223a.png">

   * scale and shift to the normalized data
  <img width="123" alt="e 6 8" src="https://user-images.githubusercontent.com/21074396/48687831-83ccdc00-ec06-11e8-996b-c34bd5e0724e.png">

## Solutions for Overfitting
   * happens if there are too many variables
   * small number of training data
   ### 1. Weight Decay
   * overfitting caused by big weight value
   * gives penalty for big weight value
   * add weight square value to loss function
   ### 2. Dropout
   : while training the model, remove neurons in hidden layer randomly

## Find Appropriate Hyperparameter
   * hyperparameter: # of neurons, batch size, learning rate ...
   * use another dataset for test hyperparameter --> validation data 
     (train data, validation data, test data)
   * find the appropriate range where the optimal hyperparameter exists

# 4. CNN
## Background
* Network with Affine layers(fully-connected layers)
<img width="659" alt="fig 7-1" src="https://user-images.githubusercontent.com/21074396/48688749-dc05dd00-ec0a-11e8-9253-f836eae0b644.png">

* CNN
<img width="657" alt="fig 7-2" src="https://user-images.githubusercontent.com/21074396/48688753-e1632780-ec0a-11e8-8138-384c4ff3ba6b.png">

* Problem with Affine layer
  - input data form is not considered
  - img data has 3-dimensional data with height, width, channel(color) but should be flattend to 1D data for Affine layer((1, 28, 28) --> (784))
  - CNN - use spatial information of 3D img data

## How CNN works
* feature map: input/output data of each CNN layer
* convolution computation with filter window
* FMA(Fused-Multipy-Add): 

<img width="648" alt="fig 7-5" src="https://user-images.githubusercontent.com/21074396/48689563-7b789f00-ec0e-11e8-840b-1cdc1c4f7d38.png">

* Padding: before doing convolution pad the input data with 0s

<img width="650" alt="fig 7-6" src="https://user-images.githubusercontent.com/21074396/48689647-c85c7580-ec0e-11e8-8ff4-83bd0e027190.png">

* input (H, W), filter (FH, FW), output (OH, OW), padding P, Stride S

<img width="246" alt="e 7 1" src="https://user-images.githubusercontent.com/21074396/48689908-cd6df480-ec0f-11e8-9391-5ae8b034b790.png">

<img width="717" alt="fig 7-13" src="https://user-images.githubusercontent.com/21074396/48689885-b4654380-ec0f-11e8-85b2-35bf581c26b3.png">

* Pooling Layer
  - reduce the height, width size
  - no variable to learn
  - \# of channels doesn't change
  - doesn't change much according to the input's change

## Implementation
 * [im2col](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/util.py#L39)
   - flatten 3D input img into large matrix for convolution
   - matrix size is usually bigger than original input cube data size

  <img width="532" alt="fig 7-18" src="https://user-images.githubusercontent.com/21074396/48691378-b6ca9c00-ec15-11e8-89ef-74e02cab43ae.png">

 * [Convolution layer](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L198)
```python
class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad
        
        # 중간 데이터（backward 시 사용）
        self.x = None   
        self.col = None
        self.col_W = None
        
        # 가중치와 편향 매개변수의 기울기
        self.dW = None
        self.db = None

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = 1 + int((H + 2*self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2*self.pad - FW) / self.stride)

        col = im2col(x, FH, FW, self.stride, self.pad)
        col_W = self.W.reshape(FN, -1).T

        out = np.dot(col, col_W) + self.b
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.x = x
        self.col = col
        self.col_W = col_W

        return out

    def backward(self, dout):
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0,2,3,1).reshape(-1, FN)

        self.db = np.sum(dout, axis=0)
        self.dW = np.dot(self.col.T, dout)
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)

        dcol = np.dot(dout, self.col_W.T)
        dx = col2im(dcol, self.x.shape, FH, FW, self.stride, self.pad)

        return dx
```

<img width="658" alt="fig 7-19" src="https://user-images.githubusercontent.com/21074396/48692923-17100c80-ec1b-11e8-8634-e607127c97cd.png">

 * [Pooling layer](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/common/layers.py#L246)

```python
class Pooling:
    def __init__(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad
        
        self.x = None
        self.arg_max = None

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = int(1 + (H - self.pool_h) / self.stride)
        out_w = int(1 + (W - self.pool_w) / self.stride)

        col = im2col(x, self.pool_h, self.pool_w, self.stride, self.pad)
        col = col.reshape(-1, self.pool_h*self.pool_w)

        arg_max = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)

        self.x = x
        self.arg_max = arg_max

        return out

    def backward(self, dout):
        dout = dout.transpose(0, 2, 3, 1)
        
        pool_size = self.pool_h * self.pool_w
        dmax = np.zeros((dout.size, pool_size))
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(dout.shape + (pool_size,)) 
        
        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)
        dx = col2im(dcol, self.x.shape, self.pool_h, self.pool_w, self.stride, self.pad)
        
        return dx
```

<img width="635" alt="fig 7-22" src="https://user-images.githubusercontent.com/21074396/48693272-46734900-ec1c-11e8-92f9-a71e39752265.png">

* [CNN](https://github.com/choppaluv/deep-learning-from-scratch/blob/master/ch07/simple_convnet.py)

```python
    self.layers = OrderedDict()
    self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'],
                                       conv_param['stride'], conv_param['pad'])
    self.layers['Relu1'] = Relu()
    self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
    self.layers['Affine1'] = Affine(self.params['W2'], self.params['b2'])
    self.layers['Relu2'] = Relu()
    self.layers['Affine2'] = Affine(self.params['W3'], self.params['b3'])

    self.last_layer = SoftmaxWithLoss()
```

<img width="646" alt="fig 7-23" src="https://user-images.githubusercontent.com/21074396/48700497-76781780-ec2f-11e8-8587-0a1d59827b86.png">


* visualize filter

<img width="654" alt="fig 7-24" src="https://user-images.githubusercontent.com/21074396/48700837-5e54c800-ec30-11e8-996e-94361e2a9853.png">

<img width="623" alt="fig 7-25" src="https://user-images.githubusercontent.com/21074396/48700845-63197c00-ec30-11e8-8b38-28293a4f7a9e.png">

<img width="647" alt="fig 7-26" src="https://user-images.githubusercontent.com/21074396/48707830-045dfd80-ec44-11e8-932b-c8ca09451f50.png">

# 5. Deep Learning
* MNIST is a simple problem so the accuracy can be high with small number of layers
## Extra skills to improve accuracy
* Ensemble
* Diminishing learning rate 
* Data augmentation: use more images by rotating or shifting the original image
   - useful when the dataset is small
   - crop: cut out an image
   - flop: flip left and right(only for image that is symmetric)

## Advantage of deep learning
* \# of variables in neuron network diminishes
  - with less # of variables more accurately
  - one 5 X 5 convolution(25 variables) can be replaced by two 3 X 3 convolution(18 variables)
  - Each layer's activation function adds nonlinearity
  - hiearchial structure makes the model to train fast

## Acceleration
 * **GPU** : appropriate for parallel numerical computation
  <img width="481" alt="fig 8-15" src="https://user-images.githubusercontent.com/21074396/48711831-915a8400-ec4f-11e8-81d4-b75e9d8f20a5.png">

 * **Distributed Learning**
  <img width="701" alt="fig 8-16" src="https://user-images.githubusercontent.com/21074396/48711996-0201a080-ec50-11e8-96bb-ab20bf6be28c.png">

 * **Precision**

    memory size or bus bandwidth can be bottleneck for deep learning acceleration
   - Memory size: save the weight and intermediate result
   - Bus bandwidth: data flows through GPU(CPU) bus exceeds the limitation

    use **half-precision** instead of single or double precision

## Application
### Object Detection
   R-CNN(Regions with Convolutional Neural Network)
   <img width="619" alt="fig 8-18" src="https://user-images.githubusercontent.com/21074396/48713558-fdd78200-ec53-11e8-936d-b80aaea66801.png">
### Segmentation
   training should be done for each pixel

   <img width="637" alt="fig 8-19" src="https://user-images.githubusercontent.com/21074396/48713758-7dfde780-ec54-11e8-8639-835283c6b805.png">

### Image Captioning
   CNN + RNN

   <img width="619" alt="fig 8-22" src="https://user-images.githubusercontent.com/21074396/48713879-c0272900-ec54-11e8-82fa-3dd985ab8935.png">

