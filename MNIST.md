## Softmax Regression
### Implementation
* GradientDescentOptimizer 
* Other better optimizer can be used (AdamOptimizer)
### Result
* Accuracy differs according to the learning rate.
* According to the table and graph below, the accuracy value is around **0.91**.
* If the learning rate is above 1.4, the accuracy value is very low because training is not done successfully.

| Learning Rate  | Accuracy |
|----------------|----------|
| 0.1  | 0.8854  |
| 0.2  | 0.8992  |
| 0.3  | 0.9073  |
| 0.4  | 0.9081  |
| 0.5  | 0.9114  |
| 0.6  | 0.913  |
| 0.7  | 0.9162  |
| 0.8  | 0.9147  |
| 0.9  | 0.9166  |
| 1.0  | 0.9114  |
| 1.1  | 0.9177  |
| 1.2  | 0.9129  |
| 1.3  | 0.909  |
| 1.4  | 0.098  |


![accuracy according to learning rate in softmax regression](https://user-images.githubusercontent.com/21074396/47654183-a05c9200-dbcd-11e8-9caa-b8a15f7fec3b.png)


## Neural Network
### Implementation
**1. Default**
* 3 layers (784 * 256, 256 * 256, 256 * 10)
 
  input: 784 = 28 * 28 (image size) & output: 10 (one-hot encoding for 0~9)
![layer structure for mnist nn](https://user-images.githubusercontent.com/21074396/47660989-8924a100-dbdb-11e8-94a2-4a195d447532.png)

**2. Xavier**
* initialize weights with xavier

**3. Deep NN** (added Deep NN in 2)
* 5 layers (784 * 512, 512 * 512, 512 * 512, 512 * 512, 512 * 10)

**4. Dropout** (added Dropout in 3)
* Overfitting problem in Deep NN
* keep_prob can be changed

### Result
* Accuracy changes according to # of layers & input, output size of each layer
* By using Xavier, cost can be dropped dramatically fast
![mnist_nn](https://user-images.githubusercontent.com/21074396/47664637-d0faf680-dbe2-11e8-9d05-76867a1c05bf.png)
* Accuracy can be improved by Xavier, Deep NN, Dropout

  (Default: 0.94, Xavier: 0.98, Deep: 0.9801, Dropout: 0.9821)

![accuracy_mnist_nn](https://user-images.githubusercontent.com/21074396/47665493-93976880-dbe4-11e8-90d6-424a2541177f.png)


## CNN
### Implementation
**1. Default**
* 2 hidden layers for Convolution and 1 Fully Connected Layer
![cnn](https://user-images.githubusercontent.com/21074396/47696565-b8262b80-dc4a-11e8-9c5b-3e93e60a6463.jpg)

**2. Deep**
* 3 hidden layers for Convolution and 2 Fully Connected Layer


**3. Ensemble**
* Ensemble: Use several models to get more accurate result
* 2 models used in 2 (Deep one)

### Result
**1. Default : 0.9873**

**2. Deep : 0.9929**

**3. Ensemble : 0.9943** 

   Each model accuracy: 0.9937, 0.9923


