from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Suppose these are your actual and predicted values:
y_true = [0, 0, 1, 1, 0, 1, 0, 1, 1, 0]
y_pred = [0, 1, 1, 1, 0, 0, 0, 1, 1, 0]

# Create Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

# Visualize
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Predicted: No Churn', 'Predicted: Churn'],
            yticklabels=['Actual: No Churn', 'Actual: Churn'])
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.title('📊 Confusion Matrix Visualization')
plt.show()
