## Feed Forward Netorks
![feedforward](https://user-images.githubusercontent.com/21074396/48989036-cee97080-f16b-11e8-8d17-8e5217c1663f.png)
* information moves in one direction (from input through hidden to output)
* information never touches a node twice
* No memory of the input they received previously --> bad in predicting what's coming next
* only considers the current input
* can't remember anything about what happened in the past, except their training

## Recurrent Neural Networks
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


## Two issues of standard RNN
* Exploding Gradients
* Vanishing Gradients

  while BPTT(Back Propagation Through Time)

## LSTM(Long Short-Term Memory)
* Enables RNN to remember their input over a long period of time
* LSTM contains their information in memory 
* composed of three gates
    - input gate
    - forget gate
    - output gate

  ![rnn_lstm](https://user-images.githubusercontent.com/21074396/48997570-c0af4a80-f193-11e8-8f0b-ba51456cbce6.png)

## Examples
### Character-level language model
![hello](https://user-images.githubusercontent.com/21074396/49055836-6ddd9d80-f23c-11e8-9866-b7c6f6f5ffa4.png)

x, y data setting
```python
idx2char = ['h', 'i', 'e', 'l', 'o']
x_data = [[0, 1, 0, 2, 3, 3]]	# hihell
x_one_hot = [[[1, 0, 0, 0, 0],
	      [0, 1, 0, 0, 0],
	      [1, 0, 0, 0, 0],
	      [0, 0, 1, 0, 0],
	      [0, 0, 0, 1, 0],
	      [0, 0, 0, 1, 0]]]

y_data = [[1, 0, 2, 3, 3, 4]]	# ihello

```
hyperparameters
```python
num_classes = 5
input_dim = 5 # one-hot size
hidden_size = 5 # output from the LSTM. 5 to directly predict one-hot
batch_size = 1 # one sentence
sequence_length = 6 # |ihello| == 6
learning_rate = 0.1
```

LSTM RNN
```python
X = tf.placeholder(tf.float32, [None, sequence_length, input_dim])	# X one-hot
Y = tf.placeholder(tf.int32, [None, sequence_length])	# Y label

cell = tf.nn.rnn_cell.LSTMCell(name='basic_lstm_cell', num_units=hidden_size, state_is_tuple=True)
initial_state = cell.zero_state(batch_size, tf.float32)
outputs, _states = tf.nn.dynamic_rnn(cell, X, initial_state=initial_state, dtype=tf.float32)
```
Fully connected layer
```python
X_for_fc = tf.reshape(outputs, [-1, hidden_size])
outputs = tf.contrib.layers.fully_connected(inputs=X_for_fc, num_outputs=num_classes, activation_fn=None)
```
loss, train
```python
# reshape out for sequence_loss
outputs = tf.reshape(outputs, [batch_size, sequence_length, num_classes])

weights = tf.ones([batch_size, sequence_length])
sequence_loss = tf.contrib.seq2seq.sequence_loss(logits=outputs, targets=Y, weights=weights)
loss = tf.reduce_mean(sequence_loss)
train = tf.train.AdamOptimizer(learning_rate=learning_rate).minimize(loss)

prediction = tf.argmax(outputs, axis=2)
```
Session run
```python
with tf.Session() as sess:
	sess.run(tf.global_variables_initializer())
	for i in range(50):
		l, _ = sess.run([loss, train], feed_dict={X: x_one_hot, Y: y_data})
		result = sess.run(prediction, feed_dict={X: x_one_hot})
		print(i, "loss:", l, "prediction: ", result, "true Y: ", y_data)
		
		result_str = [idx2char[c] for c in np.squeeze(result)]
		print("\tPrediction str: ", ''.join(result_str))
```

Result

```txt
0 loss: 1.6078763 prediction:  [[3 3 3 3 3 3]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  llllll
1 loss: 1.5102623 prediction:  [[3 3 3 3 3 3]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  llllll
2 loss: 1.4327028 prediction:  [[3 3 3 3 3 3]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  llllll

....

47 loss: 0.0012777768 prediction:  [[1 0 2 3 3 4]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  ihello
48 loss: 0.0012345857 prediction:  [[1 0 2 3 3 4]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  ihello
49 loss: 0.0011956159 prediction:  [[1 0 2 3 3 4]] true Y:  [[1, 0, 2, 3, 3, 4]]
	Prediction str:  ihello
```

### Stock Prediction
* RNN
![rnn_stock](https://user-images.githubusercontent.com/21074396/49059597-0a0fa080-f24d-11e8-8a32-867bc6cbdb03.png)

