# aimlmid2026_s_tsertsvadze25
Exam
Question 1:
    In this task I was supposed to calculate correlation between two sets of data provided on exam URL link.
For data extraction I just obtained coordinates (x,y) that were collected by hovering over each of the blue data points.
To find the linear relationship between the variables I calculated Pearson's correlation coefficient (r). 
This coefficient basically measures strength and direction of the linear relationship between two variables, it can range
from -1 (negative correlation) to +1 (positive correlation). If it is 0 or close to it than it means there is no 
correlation. For this question I used python libraries and tools that I pre-installed for this specific task to compute
the coefficient and visualize it on graph. R= 0.9905 which means almost perfect positive correlation.

![Correlation Graph](Question 1 (Correlation)/correlation_Saba.png)

Question 2: 

[Link to CSV file](https://github.com/your-username/aimlmid2026_s_tsertsvadze25/blob/main/your_filename.csv)
To develop the email classification application, I utilized Python with libraries such as Pandas for data manipulation and Scikit-Learn for machine learning.
The process began by loading the specific dataset, s_tsertsvadze25_58468.csv, into a DataFrame using pd.read_csv(). I isolated the relevant features—specifically word count, link count, capital words, and spam keyword count—into the feature matrix X, while setting the is_spam column as the target y. 
To ensure unbiased evaluation, I divided this data into training and testing sets using the train_test_split() function, allocating 70% of the data for training and keeping 30% for validation with a fixed random state to ensure reproducibility.

For the core classification engine, I instantiated a LogisticRegression model. I trained this model on the training set using the model.fit() method, which allowed the algorithm to learn the optimal weights for each feature. I also extracted these weights using model.coef_ and 
the intercept with model.intercept_ to quantitatively analyze which attributes, such as the high coefficient for links, were driving the spam predictions. After training, I validated the model's performance by generating predictions on the unseen test data with model.predict(). I assessed the results by calculating the total accuracy score and creating a confusion matrix using confusion_matrix(), which provided a detailed breakdown of correct classifications versus false positives and negatives.

To make the tool functional for end-users, I implemented a custom feature extraction function that parses raw email text strings.
This function cleans the text and programmatically counts total words, links, capitalized words, and specific spam trigger keywords to match the input format of the original training data. I then passed these extracted features into the trained model to classify manual user inputs as either "Spam" or "Legitimate" in real-time. 
Finally, I visualized the data insights using Matplotlib and Seaborn, specifically generating a heatmap for the confusion matrix and a bar chart to illustrate the coefficient weights of the different features.