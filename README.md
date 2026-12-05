Feature Encoding and Preprocessing
*Note that all results screenshots and metrics are taken setting tf.keras.utils.set_random_seed(0) and train = df.sample(frac=5/6, random_state=33)


Target variable
The network predicts ASSESSED_VALUE. Values range from tens of thousands of dollars for small lots to tens of millions for large commercial properties. In all versions the target is ASSESSED_VALUE / 1,000,000, and predictions are multiplied by 1,000,000 to get dollars. The scaling keeps the loss in a range Adam handles well, because raw dollar values would produce very large initial errors and gradients. The scale factor is a constant, so the reported errors are directly in dollars.
I also tested training on log(1 + ASSESSED_VALUE)  converting predictions back with expm1. This optimizes relative error, so a 10% miss on a cheap house counts the same as a 10% miss on an expensive building. The assignment is scored on dollar MAE, which is dominated by expensive properties. The raw-dollar target with an MAE loss reached about 260k-270k, compared with about $303k for the log target. 
Features used and how they were encoded
LAND_SIZE_SF (log-transformed then normalized). Lot sizes are heavily right-skewed. log(1 + x) compresses the range so a few very large parcels don't dominate. I used square feet and dropped LAND_SIZE_SM, which is the same quantity in different units.
YEAR_OF_CONSTRUCTION (normalised). 
LAT and LON.  The coordinates are continuous and their ordering is meaningful, so the network can learn smooth geographic trends.
ASSESSMENT_CLASS and PROPERTY_TYPE (one-hot). These are low-cardinality categories with no natural order. One-hot encoding avoids implying that one category is greater than another. PROPERTY_TYPE separates land-only from land-and-improvement properties, which are valued very differently, and ASSESSMENT_CLASS lets the network treat residential and non-residential properties differently. [If other classes such as farmland are present in the data, mention them here.]
COMM_CODE (embedding, 8 dimensions; Versions 3 and 4 only). There are a couple hundred communities, so one-hot encoding would add hundreds of sparse columns and treat each community independently. An embedding gives each community a small learned vector, so similar neighbourhoods can share information. Community captures neighbourhood desirability and housing stock, which latitude and longitude only approximate. Each community code is mapped to an integer using a vocabulary built from the training rows, and index 0 is reserved for communities not seen in training. Versions 1 and 2 omit community code, because 600 rows give too few examples per community to learn from.

Normalization
The continuous columns (year, latitude, longitude, log land size) were standardized to zero mean and unit variance. The mean and standard deviation were computed from the training set only and then applied to the test set, so no test information influences training. The one-hot columns were left as 0/1. This keeps the features on comparable scales, so gradient descent isn't dominated by large-valued columns such as the year.

Columns discarded

ADDRESS: nearly unique for every property, so it has no generalizable pattern and would let the network memorize individual rows. Its useful information is already captured by LAT, LON and COMM_CODE.
COMM_NAME: duplicates COMM_CODE, which is easier to encode.
ASSESSMENT_CLASS_DESCRIPTION: the text description of ASSESSMENT_CLASS, so it is redundant.
LAND_SIZE_SM: the same quantity as LAND_SIZE_SF in different units.





Version 1: Underfitting
Goal: demonstrate a model too simple to capture the pattern.
Design
a single Dense(1) layer, so the prediction is just a weighted sum of the inputs. House prices depend on location in a nonlinear way, which a linear model cannot represent.
Same preprocessing as other versions, described above (weighted target, normalized continuous features, one-hot categories), so the only difference between the two models is capacity.
Adam at 1e-3, MSE loss, MAE metric, 200 epochs, batch size 16, with a 20% validation split.

Results

What shows underfitting: train and validation loss are both high and nearly identical, the curve flattens early, and the loss sits closer to the baseline (predict train mean) than the larger network does (MAE $409,976.8 vs Baseline MAE $424,941.0).

Version 2: Overfitting

Version 2 reuses the Version 1 boilerplate (same cleaning, log transforms, one-hot encoding) but changes the model and training setup so it can memorize the training data.

Changes from Version 1

Model capacity: Replaced the single dense(1)  linear layer with a deep network of three hidden layers (512, 512, and 256 ReLU units) before the output layer.
Removed the earlyStopping callback so training isn't halted when validation loss stops improving.
Reduced the batch size from 256 to 16. The reduced dataset has only 600 rows, which leaves about 384 training rows after the validation split. At batch size 256 that was only 2 updates per epoch, which wasn't enough for the model to start memorizing, but at batch size 16, the model has more opportunities to memorize the data.
Results
What shows overfitting: Training loss keeps falling toward zero while validation loss flattens and then rises, leaving a widening gap between the two curves. This is the opposite of Version 1, where both losses were high and close together.

Version 3: Lowest Mean Absolute Error

Goal. Version 3 aims for the lowest mean absolute error (MAE) on the complete dataset, with a target of <$300,000. This version uses a single model.

Data and preprocessing
Version 3 uses the full csv file. Feature encoding is described in the encoding section above. The choices specific to this version are:
Split: the data was shuffled and split 5:1 into training and testing sets, with a fixed random_state so the split is the same on every run. Of the training data, 20% is held out as a validation set during training.
Target: the network is trained on the raw ASSESSED_VALUE divided by 1,000,000, and its output is multiplied by 1,000,000 to get dollars. The scaling keeps the loss in a range that Adam handles well, since raw dollar values would give very large initial errors and gradients. Because the output is converted back by a constant, the reported error is directly in dollars.
Features: year of construction, latitude, longitude, log-transformed land size, one-hot assessment class and property type, and community code as an embedding. Continuous features were standardized using training-set statistics only.
Network structure
Setting
Choice
Inputs
Two: a numeric vector (year, lat, lon, log land size, one-hot columns) and an integer community ID
Community embedding
8 dimensions, with index 0 reserved for communities not seen in training
Hidden layers
2 dense layers: 128 neurons, then 64 neurons
Activation
ReLU in hidden layers, linear output (one neuron)
Loss
Mean absolute error
Optimizer
Adam, learning rate 1e-3 (the default), gradient clipping clipnorm=1.0
Epochs
40 (could increase but training time would be too long)
Batch size
256
Early stopping
Monitors validation loss, patience 5, restores the best weights

Design choices and reasoning
MAE loss on dollars. The assignment is scored on dollar MAE, so training the network on that same quantity makes the loss match the evaluation metric. I first trained on log(1+value), which optimizes relative error. That version reached about 303k, while the raw-dollar MAE version reached 260-270k. The most likely reason is that dollar MAE is dominated by expensive properties, which a log-space loss underweights.
Gradient clipping. With a dollar-based loss, a few very expensive properties can produce large gradients. Clipping the gradient norm to 1.0 prevents any single batch from destabilizing training.
Community embedding. Neighbourhood is a strong price signal that latitude and longitude only approximate. With a couple hundred communities, an embedding is more compact than one-hot encoding and lets similar communities share information.
Moderate network size. I tested larger networks (256-128-64) and found no meaningful improvement over 128-64, so the extra capacity was not helping. The smaller network trains faster.
No explicit regularization. With roughly 500k training rows and a small network, overfitting is much less of a concern. Early stopping with best-weight restoration gives enough protection as shown in the results section below.
Batch size 256. This keeps each epoch fast on the large dataset while still giving stable gradient estimates.
40 epochs with early stopping. Early stopping ends training once validation loss stops improving, so 40 is an upper limit. Raising it from 30 to 40 gave the network more time to converge. Training went all the way to 40 epochs, meaning there could be more room for additional epochs, but I am limited by training time.

Results

The per-epoch loss is in millions of dollars. Final test output reports:
Test MAE: about 260,000-270,000 over 5 runs, 269922 for run with set seeds documented above.
Median absolute percentage error: about [0.10-0.11]
Baseline (predicting the average value for every property): median absolute percentage error 0.447
How we can tell the network achieves the desired performance
The test MAE is below the $300,000 target on every run I made 
As shown in the results figure, the training loss falls over the epochs and levels off, and the validation loss follows the same trend. The small gap between them shows the network is neither underfitting (both losses stuck high, as in Version 1) nor overfitting (training loss falling while validation loss rises, as in Version 2).
The median percentage error is about 0.11, compared with 0.447 for the baseline, so the network predicts typical properties well beyond the average.
The test MAE is close to the final validation MAE, so the performance holds on rows the network didn't train on.

Version 4: Split models (RE and NR)
Goal: Train two separate networks, one for residential (RE) properties and one for non-residential (NR) properties, and examine the difference between their mean absolute errors. Version 4 is deliberately identical to Version 3 apart from the split, so any difference in results comes from separating the classes rather than from other settings. 
Design
The cleaned data was shuffled and split 5:1 once, using the same random_state seed as Version 3. The training and test rows were then divided by ASSESSMENT_CLASS. Each network trains only on its own class's rows, and each test row is sent only to the matching network. Both versions are therefore scored on the same test rows. 
Features are encoded as described in the encoding section. Normalization statistics and the community vocabulary come from each model's own training rows only, so no test information leaks into either model.
Same architecture as Version 3 (8-d community embedding, 128-64 dense layers, linear output) for each model, so any difference comes from the split rather than the network.
Filtering to RE and NR means the combined result covers those two classes only. If Version 3 was scored on farmland rows as well, the two combined numbers are not strictly like-for-like. 
Combined MAE is the average of the two MAEs weighted by test-set size, which equals pooling every row's absolute error. Adding the two MAEs together would not be meaningful, because the classes have very different row counts.



Results



The two models show a large, expected gap in dollar error that comes from the scale and variability of non-residential property values, not from a flaw in the NR model. The split gives a combined MAE of $267,147, below the $300,000 target and about equal to Version 3.
Splitting did not meaningfully change the combined MAE. With identical preprocessing, split and seed, the two-model version had an MAE of $267,147 and the single model (Version 3) scored $269,922. That is a difference of about 1%, which is within the run-to-run variation seen in Version 3 (about $260k to $270k), so I do not claim that the split is better. A plausible reason is that the single network already receives the class as an input and can learn separate behaviour for each class, while the split gives each network less data, particularly NR, which has far fewer training rows. These effects roughly cancel.

