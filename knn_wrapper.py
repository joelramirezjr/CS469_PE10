from sklearn.neighbors import KNeighborsClassifier
from sklearn import datasets
import pandas as pd
import csv
from typing import List, Optional



class knnWrapperClass:
    def __init__(self):
        # Hold the model and the training/test data
        self.knn: Optional[KNeighborsClassifier] = None
        self.df_train: Optional[pd.DataFrame] = None
        self.df_train_target: Optional[pd.Series] = None
        self.df_test: Optional[pd.DataFrame] = None
        self.df_test_target: Optional[pd.Series] = None

    def train(self, neighbors: int):
        """
        Train a KNN model with the given number of neighbors (k).
        """
        if self.df_train is None or self.df_train_target is None:
            raise ValueError("Training data not loaded. Call import_train_file() first.")

        # Make a KNN model with k neighbors
        self.knn = KNeighborsClassifier(n_neighbors=neighbors)
        # Train (fit) the model using the training data
        self.knn.fit(self.df_train, self.df_train_target)

    def predict(self) -> List[int]:
        """
        Predict labels for the test data.
        Returns a list of numbers (class labels).
        """
        if self.knn is None:
            raise ValueError("Model not trained. Call train() first.")
        if self.df_test is None:
            raise ValueError("Test data not loaded. Call import_test_file() first.")

        # Use the trained model to predict labels for the test data
        preds = self.knn.predict(self.df_test)
        return preds.tolist()  # Turn into a plain Python list

    def import_train_file(self, trainDataFile: str, trainTargetFile: str) -> None:
        """
        Load the training data and training labels from CSV files.
        """
        # Features (the measurements)
        self.df_train = pd.read_csv(trainDataFile)
        # Labels (the class each row belongs to)
        target_df = pd.read_csv(trainTargetFile)
        self.df_train_target = target_df.squeeze()  # flatten to 1D

    def import_test_file(self, testDataFile: str, testTargetFile: str) -> None:
        """
        Load the test data and test labels from CSV files.
        """
        # Features (the measurements we want to predict)
        self.df_test = pd.read_csv(testDataFile)
        # Labels (the real answers for checking accuracy)
        target_df = pd.read_csv(testTargetFile)
        self.df_test_target = target_df.squeeze()