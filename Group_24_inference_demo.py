import json
from Group_24_predictor_interface import PlayerPredictor

if __name__ == "__main__":

    print("Initializing predictor (this may take a moment)...")
    predictor = PlayerPredictor()
    
    if predictor.model: 
        
        players_to_predict = [
            {
                'PlayerID': 9002, # from dataset, actual is high
                'Age': 22,
                'Gender': 'Female',
                'Location': 'USA',
                'GameGenre': 'Sports',
                'PlayTimeHours': 8.2,
                'InGamePurchases': 0,
                'GameDifficulty': 'Easy',
                'SessionsPerWeek': 16,
                'AvgSessionDurationMinutes': 142,
                'PlayerLevel': 35,
                'AchievementsUnlocked': 41
            },
            {
                'PlayerID': 9000, # from dataset, actual is medium
                'Age': 43,
                'Gender': 'Male',
                'Location': 'Other',
                'GameGenre': 'Strategy',
                'PlayTimeHours': 16.27,
                'InGamePurchases': 0,
                'GameDifficulty': 'Medium',
                'SessionsPerWeek': 6,
                'AvgSessionDurationMinutes': 108,
                'PlayerLevel': 79,
                'AchievementsUnlocked': 25
            },
            {
                'PlayerID': 99999, # made up player for demo purposes
                'Age': 30,
                'Gender': 'Male',
                'Location': 'Europe',
                'GameGenre': 'RPG',
                'PlayTimeHours': 45.8,
                'InGamePurchases': 1,
                'GameDifficulty': 'Hard',
                'SessionsPerWeek': 20,
                'AvgSessionDurationMinutes': 240,
                'PlayerLevel': 99,
                'AchievementsUnlocked': 50
            }
        ]
        
        predictions = predictor.predict(players_to_predict)
        
        print("\n--- Batch Prediction Results ---")
        # Use json.dumps for a clean print
        print(json.dumps(predictions, indent=2))
        print("--------------------------------")
    
    else:
        print("Failed to initialize predictor. Prediction script did not run.")
