import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import List, Dict, Any
import warnings
import joblib

warnings.filterwarnings('ignore', category=FutureWarning)
tf.get_logger().setLevel('ERROR')

class PlayerPredictor:
    MODEL_PATH = 'gaming_model.h5'
    SCALER_PATH = 'scaler.joblib'
    LABEL_ENCODER_PATH = 'label_encoder.joblib'
    COLUMNS_PATH = 'training_columns.joblib'
    
    def __init__(self):
        print("--- Initializing PlayerPredictor ---")
        try:
            self.model = load_model(self.MODEL_PATH)
            self.scaler = joblib.load(self.SCALER_PATH)
            self.le = joblib.load(self.LABEL_ENCODER_PATH)
            self.training_columns = joblib.load(self.COLUMNS_PATH)
            
            print(f"Model input layer expects {len(self.training_columns)} features.")
            print("--- Artifacts loaded successfully ---")
            
        except Exception as e:
            print(f"Error during artifact loading: {e}")

    def predict(self, players_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Predicts the engagement level for a list of players.
        
        Args:
            players_data_list (List[Dict]): 
                A list of dictionaries, where each dict represents a player.
                Each dict MUST include a 'PlayerID'.
            
        Returns:
            List[Dict[str, Any]]: 
                A list of dictionaries, e.g.,
                [{'PlayerID': 101, 'predicted_engagement_level': 'Medium'},
                 {'PlayerID': 102, 'predicted_engagement_level': 'High'}]
        """
        if not self.model:
            print("Error: Model is not loaded. Cannot predict.")
            return []

        try:
            new_data_df = pd.DataFrame(players_data_list)
            
            if 'PlayerID' not in new_data_df.columns:
                raise ValueError("Input data must contain a 'PlayerID' for each player.")
            
            player_ids = new_data_df['PlayerID']
            new_data_df_features = new_data_df.drop(columns=['PlayerID'])

            # one-hot encoding
            new_data_encoded = pd.get_dummies(new_data_df_features)
            
            # align columns to match the training data
            new_data_reindexed = new_data_encoded.reindex(
                columns=self.training_columns, 
                fill_value=0
            )
            
            # scale the data using the fitted scaler
            new_data_scaled = self.scaler.transform(new_data_reindexed)
            
            # make predictions for the whole batch
            predictions_raw = self.model.predict(new_data_scaled, verbose=0)
            
            # process results
            predicted_indices = np.argmax(predictions_raw, axis=1)
            predicted_labels = self.le.inverse_transform(predicted_indices)
            
            # format the final output
            results = []
            for pid, label in zip(player_ids, predicted_labels):
                results.append({
                    'PlayerID': pid,
                    'predicted_engagement_level': label
                })
            
            return results
        
        except Exception as e:
            print(f"Error during prediction: {e}")
            return []
