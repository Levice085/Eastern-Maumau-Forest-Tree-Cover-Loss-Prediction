#Saving the class
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

class Preprocessor:
    def __init__(self, feature_columns, scale=True):
        #Require a list or tuple of column names
        if not isinstance(feature_columns, (list, tuple)):
            raise TypeError("feature_columns must be a list or tuple")

        #Reject an empty feature list
        if not feature_columns:
            raise ValueError("At least one predictor must be provided")

        #Requires a valid column names
        if not all(isinstance(name, str) and name.strip()
                   for name in feature_columns):
            raise ValueError("Feature names must be non-empt strings")

        #Reject duplicate feature names
        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("Feature names must not contain duplicates")

        #Prevent the target from being used as a predictor
        if "loss_2025" in feature_columns:
            raise ValueError("loss-2025 is the target, not a predictor")

        #Require an explicit boolean scaling choice
        if not isinstance(scale, bool):
            raise TypeError("scale must be a True or False")

        #Copy the list so changes to the original do not affect this object
        self._feature_columns = list(feature_columns)
        self._scale = scale

    def build(self):
        '''Return a fresh preprocessing component for fitting'''
        if self._scale:
            transformer = StandardScaler()
        else:
            transformer = "passthrough"
        return ColumnTransformer(
            transformers = [
                ("numeric", transformer, self._feature_columns)
            ],
            remainder="drop"
        )
