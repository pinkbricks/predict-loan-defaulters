## Credit default prediction with tree based models
I chose tree-based models partly as a learning exercise, to see how the metrics improve as model complexity grows, and partly because they are widely used in credit scoring.

They're also interpretable which is important in credit risk. Sometimes, a customer may want to know why they've been rejected and decision trees are stratforward to interpret.

### Data
URL -> 
The target variable is status (default vs no default)
```json
{
  "status": "credit status",
  "seniority": "job seniority (years)",
  "home": "type of home ownership",
  "time": "time of requested loan",
  "age": "client's age",
  "marital": "marital status",
  "records": "existence of records",
  "job": "type of job",
  "expenses": "amount of expenses",
  "income": "amount of income",
  "assets": "amount of assets",
  "debt": "amount of debt",
  "amount": "amount requested for loan",
  "price": "price of good"
}
```

### My modelling approach
I compared 3 models:
* decision trees
* random forests
* xgboost

I started with a baseline model, then tuned hyperparameters and evaluated on the test set.
#### The metrics
I used roc-auc, recall, precision and F1-score.

I tuned hyperparameters on ROC-AUC, which measures how well a model separates defaulters from non-defaulters across all classification thresholds.

I paid more attention to recall because missing defaulters is more costly than flagging a non-defaulter. In the end I ended up choosing the model which had the best balance between recall and precision.

I also experimented with different classification thresholds rather than relying on the default 0.5. A threshold of 0.3 gave me the highest F1 score.


#### Decision trees
I started with a basic Decision Tree using default parameters then tuned max_depth and min_samples_leaf to see how restricting complexity affects performance. Best parameters were max_depth=10 and min_samples_leaf=100.

Untuned model:
| Metric | Validation |
|---|---:|
| ROC-AUC | 0.667 |
| Recall | 0.498 |

After tuning, the best cross-validation ROC-AUC was 0.790.
On the test set, using a threshold of 0.5, the recall was below the  untuned model at 0.398. So I tested several thresholds. threshold=0.3 had the best balance of precision and recall. The model identifies more defaulters but the drop in precision meant it flagged a bit more non-defaulters as well.

| Metric | Test (0.5) | Test (0.3) |
|---|---:|---:|
| ROC-AUC | 0.801 | 0.801 |
| Recall | 0.398 | 0.685 |
| Precision | 0.685 | 0.546 |
| F1 | - | 0.608 |


#### Random forests

The untuned model improved the AUC score over decision trees but had lower recall. However, after tuning, recall improved. Like decision trees the 0.3 threshold had the best F1 score.

The baseline:
| Metric | Validation (Baseline) |
|---|---:|
| ROC-AUC | 0.820 |
| Recall | 0.454 |

Tuned random forest at 0.5 and 0.3 threshold:

| Metric | Test (0.5) | Test (0.3) |
|---|---:|---:|
| ROC-AUC | 0.841 | 0.841 |
| Recall | 0.422 | 0.745 |
| Precision | 0.741 | 0.568 |
| F1 | - | 0.645 |

The Random Forest had a higher recall than the Decision Tree at the 0.3 threshold and also improved its F1 score.

| **model** | **threshold** | **auc** | **recall** | **precision** | **f1** |       |
| --------: | ------------: | ------: | ---------: | ------------: | -----: | ----- |
|         1 | Random Forest |     0.3 |      0.841 |         0.745 |  0.568 | 0.645 |
|         0 | Decision Tree |     0.3 |      0.801 |         0.685 |  0.546 | 0.608 |

You can see the tradeoff of increasing recall. This is the 0.5 threshold confusion matrix:

![random forest confusion matrix, threshold 0.5](./assets/cm_rf_0.5.png)

And this is the 0.3 threshold confusion matrix.
![random forest confusion matrix, threshold=0.3](./assets/cm_rf_0.3.png)

It increased the number of defaulters we're flagging but it also increased the number of non-defaulters we're defaulting.

#### XGBoost
XGBoost is known to perform really well on tabular data like this so I was curious so I was curious to see by how much it would outperform the other models.

Even without tuning, it achieved a higher auc score than my initial models. However the recall is not much higher than the decision tree baseline. 
| Metric | Validation (Baseline) |
|---|---:|
| ROC-AUC | 0.835 |
| Recall | 0.490 |
| Precision | 0.647 |

I then tuned its hyperparameters, including learning_rate, max_depth, and min_child_weight, to see whether I could improve performance further.
These are the results of the best cv model at threshold 0.5 and 0.3.

| Metric | Test (0.5) | Test (0.3) |
|---|---:|---:|
| ROC-AUC | 0.837 | 0.842 |
| Recall | 0.526 | 0.721 |
| Precision | 0.688 | 0.595 |
| F1 | - | 0.652 |


Random forest has the highest recall followed by xgboost. It's F1 score is however just below XGBoost. The difference is very small.

| Model | Threshold | AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.3 | 0.841 | 0.745 | 0.568 | 0.645 |
| XGBoost | 0.3 | 0.842 | 0.721 | 0.595 | 0.652 |
| Decision Tree | 0.3 | 0.801 | 0.685 | 0.546 | 0.608 |

 I decided to go with random forest because identifying as many defaulters as possible was my priority, and it performed best on recall.


### Fairness in credit risk models
Fairness metrics check whether the model treats different groups of people  equally. A group shouldn't get a worse deal for reasons that aren't their fault.

I started by investigating marital status and found that:
* 18-25 applicants: Half of them would have repaid their loan but were wrongly flagged as risky. The model however catches most young people who really default (85%), so it's being very cautious with this group, but honest borrowers pay the price.
* Older applicants (56+): The model catches only about 27% of them, compared with 70% to 85% in the other age groups. This group is small, about 64 people in the test set, so the result rests on very few defaulter