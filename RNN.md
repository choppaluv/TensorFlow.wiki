### Feed Forward Netorks
![feedforward](https://user-images.githubusercontent.com/21074396/48989036-cee97080-f16b-11e8-8d17-8e5217c1663f.png)
* information moves in one direction (from input through hidden to output)
* information never touches a node twice
* No memory of the input they received previously --> bad in predicting what's coming next
* only considers the current input
* can't remember anything about what happened in the past, except their training

### Recurrent Neural Networks
![rnn_ff](https://user-images.githubusercontent.com/21074396/48989250-c47ba680-f16c-11e8-87fb-efe2cb0e454f.png)
* sequence of data contains crucial information about what is coming next
* information cycles through a loop
* when it makes decision, consider the current input and also what it has learned from the inputs it received previously
* RNN has two inputs : present and the recent past
* apply weight to the current and previous input

   ![rnn_fn](https://user-images.githubusercontent.com/21074396/48992722-c2214880-f17c-11e8-859c-0ec96f08368c.png)

* one-to-one in Feed Forward. one-to-many, many-to-one, many-to-many in RNN
    - one-to-many: image captioning
    - many-to-one: sentence --> sentiment
    - many-to-many: machine translation, video classification

![types](https://user-images.githubusercontent.com/21074396/48989739-eece6380-f16e-11e8-97e2-31d956d478a3.png)
     
* unrolling
![unroll](https://user-images.githubusercontent.com/21074396/48989975-e9bde400-f16f-11e8-873f-4c8a1e3063de.png)


### Two issues of standard RNN
* Exploding Gradients
* Vanishing Gradients

  while BPTT(Back Propagation Through Time)

### LSTM(Long Short-Term Memory)
* Enables RNN to remember their input over a long period of time
* LSTM contains their information in memory 
* composed of three gates
    - input gate
    - forget gate
    - output gate

  ![rnn_lstm](https://user-images.githubusercontent.com/21074396/48997570-c0af4a80-f193-11e8-8f0b-ba51456cbce6.png)